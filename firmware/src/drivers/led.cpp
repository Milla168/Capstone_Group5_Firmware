#include "drivers/include/led.h"

esp_err_t Led::init(gpio_num_t pin, bool activeHigh)
{
    pin_ = pin;
    activeHigh_ = activeHigh;
    gpio_config_t cfg = {};
    cfg.pin_bit_mask = 1ULL << pin_;
    cfg.mode = GPIO_MODE_OUTPUT;
    esp_err_t err = gpio_config(&cfg);
    set(false);
    return err;
}

void Led::set(bool on)
{
    gpio_set_level(pin_, (on == activeHigh_) ? 1 : 0);
}
