#pragma once
#include "esp_err.h"
#include "board/include/i2c_bus.h"

namespace board {

// NVS, I2C bus and any board-level GPIO setup. Call first in app_main.
esp_err_t init();

I2cBus& i2c();
I2cDevice& imu();         // LSM6DSOX at I2C_ADDR_IMU
I2cDevice& fuelGauge();   // fuel gauge at I2C_ADDR_FUEL_GAUGE

}  // namespace board
