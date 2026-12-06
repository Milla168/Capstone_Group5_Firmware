// motion.cpp
// Two tasks on MOTION_TASK_CORE:
//   sample task (high priority): reads the IMU every sample period into a ring
//     buffer. Every STRIDE samples it copies the last WINDOW_LENGTH samples,
//     oldest first, into s_window and wakes the inference task.
//   inference task (lower priority): runs the model on s_window, feeds the
//     result to stitch_detect and posts EVT_STITCH.
// Kept apart so Invoke() never delays a sample.

#include "services/include/motion.h"

#include <atomic>
#include <cstring>
#include "esp_check.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/task.h"

#include "common/include/app_config.h"
#include "common/include/imu_types.h"
#include "common/include/queue_events.h"
#include "drivers/include/lsm6dsox.h"
#include "model/include/model_params.h"
#include "services/include/inference.h"
#include "services/include/stitch_detect.h"

static const char* TAG = "motion";

static_assert(configTICK_RATE_HZ % SAMPLE_RATE_HZ == 0,
              "sample period must be a whole number of FreeRTOS ticks");
constexpr TickType_t SAMPLE_PERIOD_TICKS = configTICK_RATE_HZ / SAMPLE_RATE_HZ;

static QueueHandle_t     s_app_queue   = nullptr;
static TaskHandle_t      s_sample_task = nullptr;
static TaskHandle_t      s_infer_task  = nullptr;
static std::atomic<bool> s_running{false};

// Bumped on every start; windows from an earlier run are not counted.
static std::atomic<uint32_t> s_generation{0};
static std::atomic<uint32_t> s_stitch_count{0};

// ---- Sample task state (only the sample task touches these) ----
static float   s_ring[WINDOW_LENGTH][NUM_CHANNELS];
static int     s_head;            // next slot to write; the oldest sample once full
static int     s_filled;
static int     s_since_window;    // samples since the last window was handed off
static int64_t s_start_us;
static int     s_fail_streak;
static int64_t s_last_fail_log_us;

// ---- Handoff to the inference task ----
// The sample task writes these only while s_window_busy is false;
// the inference task reads them only while it is true.
static float             s_window[WINDOW_LENGTH][NUM_CHANNELS];
static uint32_t          s_window_t_ms;
static uint32_t          s_window_gen;
static std::atomic<bool> s_window_busy{false};

// ---------------------------------------------------------------------------
// Sample task
// ---------------------------------------------------------------------------

static void reset_sampling()
{
    s_head         = 0;
    s_filled       = 0;
    s_since_window = 0;
    s_fail_streak  = 0;
    s_start_us     = esp_timer_get_time();
    s_generation.fetch_add(1);
}

static void on_read_failed(esp_err_t err)
{
    s_fail_streak++;
    const int64_t now = esp_timer_get_time();
    if (now - s_last_fail_log_us < IMU_FAIL_LOG_INTERVAL_MS * 1000LL) {
        return;
    }
    s_last_fail_log_us = now;
    if (s_fail_streak >= IMU_READ_FAIL_LIMIT) {
        ESP_LOGE(TAG, "IMU lost: %d reads failed in a row (%s)", s_fail_streak, esp_err_to_name(err));
    } else {
        ESP_LOGW(TAG, "IMU read failed (%s)", esp_err_to_name(err));
    }
}

static void push_sample(const imu_sample_t& s)
{
    float* row = s_ring[s_head];
    row[0] = s.ax; row[1] = s.ay; row[2] = s.az;
    row[3] = s.gx; row[4] = s.gy; row[5] = s.gz;

    s_head = (s_head + 1) % WINDOW_LENGTH;
    if (s_filled < WINDOW_LENGTH) s_filled++;
    s_since_window++;
}

static void hand_off_window()
{
    if (s_window_busy.load()) {
        ESP_LOGW(TAG, "inference still busy, window skipped");
        return;
    }
    // Unroll the ring oldest-first: [head, end) then [0, head).
    const int older = WINDOW_LENGTH - s_head;
    memcpy(s_window[0],     s_ring[s_head], older  * sizeof(s_ring[0]));
    memcpy(s_window[older], s_ring[0],      s_head * sizeof(s_ring[0]));
    s_window_t_ms = static_cast<uint32_t>((esp_timer_get_time() - s_start_us) / 1000);
    s_window_gen  = s_generation.load();

    s_window_busy.store(true);
    xTaskNotifyGive(s_infer_task);
}

static void sample_task(void*)
{
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);   // wait for motion_start()
        reset_sampling();
        TickType_t last_wake = xTaskGetTickCount();

        while (s_running.load()) {
            xTaskDelayUntil(&last_wake, SAMPLE_PERIOD_TICKS);
            if (ulTaskNotifyTake(pdTRUE, 0) > 0) {   // motion_start() again while running
                reset_sampling();
            }

            imu_sample_t s;
            const esp_err_t err = lsm6dsox_read(&s);
            if (err != ESP_OK) {
                on_read_failed(err);
                continue;
            }
            s_fail_streak = 0;
            push_sample(s);

            if (s_filled == WINDOW_LENGTH && s_since_window >= STRIDE) {
                s_since_window = 0;
                hand_off_window();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Inference task
// ---------------------------------------------------------------------------

static void inference_task(void*)
{
    uint32_t last_gen = 0;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);   // a window is ready

        const uint32_t gen  = s_window_gen;
        const uint32_t t_ms = s_window_t_ms;
        if (gen != last_gen) {   // new run: forget the previous run's state
            stitch_detect_reset();
            last_gen = gen;
        }

        float prob = 0.0f;
        const int64_t t0  = esp_timer_get_time();
        const esp_err_t err = inference_run(s_window, &prob);
        const int64_t dt_us = esp_timer_get_time() - t0;
        s_window_busy.store(false);   // the sample task may refill s_window from here on

        if (err != ESP_OK) {
            ESP_LOGW(TAG, "inference failed (%s)", esp_err_to_name(err));
            continue;
        }
        ESP_LOGI(TAG, "t=%lu ms prob=%.3f invoke=%lld us", (unsigned long)t_ms, prob, (long long)dt_us);

        if (gen != s_generation.load()) {
            continue;   // motion was restarted while this window was in flight
        }
        if (stitch_detect_update(prob)) {
            s_stitch_count.fetch_add(1);

            app_event_t ev = {};
            ev.type              = EVT_STITCH;
            ev.data.stitch.prob  = prob;
            ev.data.stitch.t_ms  = t_ms;
            if (xQueueSend(s_app_queue, &ev, 0) != pdTRUE) {
                ESP_LOGW(TAG, "app queue full, stitch event dropped");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

esp_err_t motion_init(QueueHandle_t app_queue)
{
    ESP_RETURN_ON_FALSE(app_queue, ESP_ERR_INVALID_ARG, TAG, "no app queue");
    ESP_RETURN_ON_FALSE(!s_sample_task, ESP_ERR_INVALID_STATE, TAG, "already initialised");
    s_app_queue = app_queue;

    ESP_RETURN_ON_ERROR(inference_init(), TAG, "inference init");

    BaseType_t ok = xTaskCreatePinnedToCore(inference_task, "infer", INFER_TASK_STACK_BYTES,
                                            nullptr, INFER_TASK_PRIORITY, &s_infer_task,
                                            MOTION_TASK_CORE);
    ESP_RETURN_ON_FALSE(ok == pdPASS, ESP_ERR_NO_MEM, TAG, "create inference task");

    ok = xTaskCreatePinnedToCore(sample_task, "sample", SAMPLE_TASK_STACK_BYTES,
                                 nullptr, SAMPLE_TASK_PRIORITY, &s_sample_task,
                                 MOTION_TASK_CORE);
    ESP_RETURN_ON_FALSE(ok == pdPASS, ESP_ERR_NO_MEM, TAG, "create sample task");
    return ESP_OK;
}

void motion_start()
{
    configASSERT(s_sample_task);
    s_running.store(true);
    xTaskNotifyGive(s_sample_task);
}

void motion_stop()
{
    s_running.store(false);
}

uint32_t motion_get_stitch_count()
{
    return s_stitch_count.load();
}