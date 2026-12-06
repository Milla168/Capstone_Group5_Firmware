// motion.h
// Motion service: samples the IMU at SAMPLE_RATE_HZ, runs the model every STRIDE
// samples and posts EVT_STITCH to the app queue. Runs two tasks on MOTION_TASK_CORE.

#pragma once

#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

// Call once, after lsm6dsox_init(). Initialises inference and creates the tasks (idle).
esp_err_t motion_init(QueueHandle_t app_queue);

// Start sampling from an empty window; t_ms restarts at 0. Calling it while
// running restarts the same way.
void motion_start();

// Stop sampling. Takes effect within one sample period.
void motion_stop();

// total stitches detected; safe to read from any task
uint32_t motion_get_stitch_count();   