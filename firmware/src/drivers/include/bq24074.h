// Charging IC Driver Header

#pragma once
#include "driver/gpio.h"
#include "board/include/pins.h"

// TI BQ24074 charger: GPIO-only (PGOOD open-drain, active low)
class Bq24074 {
public:
    esp_err_t init(gpio_num_t pgood);
    bool powerGood() const;  // input power present

private:
    gpio_num_t pgood_ = PIN_PGOOD;
};
