#include <cstdio>
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "board/include/board_init.h"
#include "drivers/include/lsm6dsox.h"

extern "C" void app_main()
{
    ESP_ERROR_CHECK(board::init());
    ESP_ERROR_CHECK(lsm6dsox_init());

    imu_sample_t s;
    for (;;) {
        if (lsm6dsox_read(&s) == ESP_OK) {
            printf("a=%6.3f %6.3f %6.3f g   g=%8.2f %8.2f %8.2f dps\n",
                   s.ax, s.ay, s.az, s.gx, s.gy, s.gz);
        } else {
            printf("read failed\n");
        }
        vTaskDelay(pdMS_TO_TICKS(100));
    }
}


// // main.cpp -- TEMPORARY bring-up for the motion pipeline (IMU -> model -> stitch events).
// // Replaced by the app task / state machine later.

// #include "esp_log.h"
// #include "freertos/FreeRTOS.h"
// #include "freertos/queue.h"

// #include "board/include/board_init.h"
// #include "common/include/queue_events.h"
// #include "drivers/include/lsm6dsox.h"
// #include "services/include/motion.h"

// static const char *TAG = "main";

// constexpr int kAppQueueLen = 16;

// extern "C" void app_main()
// {
//     ESP_ERROR_CHECK(board::init());
//     ESP_ERROR_CHECK(lsm6dsox_init());

//     QueueHandle_t app_queue = xQueueCreate(kAppQueueLen, sizeof(app_event_t));
//     configASSERT(app_queue);

//     ESP_ERROR_CHECK(motion_init(app_queue));
//     motion_start();
//     ESP_LOGI(TAG, "motion started, waiting for stitches");

//     uint32_t total = 0;
//     app_event_t ev;
//     for (;;) {
//         if (xQueueReceive(app_queue, &ev, portMAX_DELAY) != pdTRUE) continue;
//         if (ev.type == EVT_STITCH) {
//             total++;
//             printf("STITCH total=%lu prob=%.3f t=%lu ms\n", (unsigned long)total,
//                    ev.data.stitch.prob, (unsigned long)ev.data.stitch.t_ms);
//         }
//     }
// }
