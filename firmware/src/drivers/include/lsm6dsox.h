// lsm6dsox.h
// LSM6DSOX driver: configures the IMU and reads one sample in the model's units.
// Uses board::imu() for I2C. Used by motion.cpp.

#pragma once

#include "esp_err.h"
#include "common/include/imu_types.h"

// Check WHO_AM_I, reset the chip, then set rate and full-scale ranges.
// Call once, after board::init().
esp_err_t lsm6dsox_init();

// Burst-read gyro and accel, converted to g and deg/s.
// Does not log on failure; motion.cpp counts and rate-limits read errors.
esp_err_t lsm6dsox_read(imu_sample_t* out);