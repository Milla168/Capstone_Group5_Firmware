#pragma once
#include "driver/gpio.h"

class Led {
public:
    esp_err_t init(gpio_num_t pin, bool activeHigh = true);
    void set(bool on);

private:
    gpio_num_t pin_ = GPIO_NUM_NC;
    bool activeHigh_ = true;
};
