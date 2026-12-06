// app_config.h
// Timing, task and queue settings for the firmware (not tied to the model;
// model constants live in model/include/model_params.h).
// Used by motion.cpp and main.cpp.

#pragma once

// ---------------------------------------------------------------------------
// Motion tasks (both on one core)
// ---------------------------------------------------------------------------

// Core 1 is reserved for motion so BLE (core 0) can't delay a 10 ms sample.
constexpr int MOTION_TASK_CORE = 1;

// Sampling: highest of our tasks, below ESP-IDF's own timer/IPC tasks (max is 24).
constexpr int SAMPLE_TASK_PRIORITY    = 20;
constexpr int SAMPLE_TASK_STACK_BYTES = 3 * 1024;

// Inference: below sampling so Invoke() never delays a sample, above app/comms.
constexpr int INFER_TASK_PRIORITY     = 10;
// TFLite Invoke() and the float formatting in the timing log need the room.
constexpr int INFER_TASK_STACK_BYTES  = 8 * 1024;

// One failed I2C read is normal noise; this many in a row means the IMU is gone.
constexpr int IMU_READ_FAIL_LIMIT        = 10;
constexpr int IMU_FAIL_LOG_INTERVAL_MS   = 1000;

// Battery Sampling
constexpr int BATTERY_POLL_PERIOD_MS = 60 * 1000;

// ---------------------------------------------------------------------------
// Queues
// ---------------------------------------------------------------------------

constexpr int APP_QUEUE_LENGTH = 16;
