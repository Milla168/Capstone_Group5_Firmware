#include "drivers/include/bq24074.h"

esp_err_t Bq24074::init(gpio_num_t pgood)
{
    pgood_ = pgood;

    gpio_config_t cfg = {};
    cfg.pin_bit_mask = (1ULL << pgood_);
    cfg.mode = GPIO_MODE_INPUT;
    cfg.pull_up_en = GPIO_PULLUP_DISABLE;  
    cfg.pull_down_en = GPIO_PULLDOWN_DISABLE;
    cfg.intr_type = GPIO_INTR_DISABLE;     // TODO: interrupt on PGOOD to detect plug-in
    return gpio_config(&cfg);
}

bool Bq24074::powerGood() const { return gpio_get_level(pgood_) == 0; }