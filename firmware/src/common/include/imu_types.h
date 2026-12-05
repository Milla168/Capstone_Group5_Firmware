// imu_types.h
// One IMU sample in the units and axis frame the model was trained on.
// Filled by lsm6dsox_read(), consumed by motion.cpp.

#pragma once

typedef struct {
    float ax, ay, az;   // acceleration, g
    float gx, gy, gz;   // angular rate, deg/s
} imu_sample_t;
