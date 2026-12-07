
// main.cpp -- TEMPORARY bring-up for the motion pipeline (IMU -> model -> stitch events).
// Replaced by the app task / state machine later.

#include <cstdio>
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "board/include/board_init.h"
#include "common/include/app_config.h"
#include "common/include/queue_events.h"
#include "drivers/include/lsm6dsox.h"
#include "services/include/motion.h"
#include "app/include/stitch_session.h"

static const char* TAG = "main";

extern "C" void app_main()
{
    ESP_ERROR_CHECK(board::init());
    ESP_ERROR_CHECK(lsm6dsox_init());
    session_reset();

    QueueHandle_t app_queue = xQueueCreate(APP_QUEUE_LENGTH, sizeof(app_event_t));
    configASSERT(app_queue);
    ESP_ERROR_CHECK(motion_init(app_queue));

    // Stop/restart check: run 5.5 s, stop 3 s, restart. Remove once verified.
    motion_start();
    ESP_LOGI(TAG, "motion started");
    vTaskDelay(pdMS_TO_TICKS(5500));
    motion_stop();
    ESP_LOGI(TAG, "motion stopped");
    vTaskDelay(pdMS_TO_TICKS(3000));
    motion_start();
    ESP_LOGI(TAG, "motion restarted");

    app_event_t ev;
    for (;;) {
        if (xQueueReceive(app_queue, &ev, portMAX_DELAY) != pdTRUE) continue;
        if (ev.type == EVT_STITCH) {
            const uint32_t total = session_add_stitch();
            printf("STITCH total=%lu prob=%.3f t=%lu ms\n", (unsigned long)total,
                ev.data.stitch.prob, (unsigned long)ev.data.stitch.t_ms);
        } 
    }
}