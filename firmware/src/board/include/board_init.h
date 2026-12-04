#pragma once
#include "esp_err.h"
#include "board/include/i2c_bus.h"

namespace board {

// NVS, I2C bus and any board-level GPIO setup. Call first in app_main.
esp_err_t init();

I2cBus& i2c();

}  // namespace board
