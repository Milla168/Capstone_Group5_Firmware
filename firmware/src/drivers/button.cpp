#include "drivers/include/button.h"

Button::Button(gpio_num_t pin, bool activeLow, uint32_t longPressMs)
    : pin_(pin), activeLow_(activeLow), longPressMs_(longPressMs) {}

esp_err_t Button::init()
{
    gpio_config_t cfg = {};
    cfg.pin_bit_mask = 1ULL << pin_;
    cfg.mode = GPIO_MODE_INPUT;
    cfg.pull_up_en = activeLow_ ? GPIO_PULLUP_ENABLE : GPIO_PULLUP_DISABLE;
    cfg.pull_down_en = GPIO_PULLDOWN_DISABLE;
    cfg.intr_type = GPIO_INTR_DISABLE;
    esp_err_t err = gpio_config(&cfg);

    stable_ = lastRaw_ = readRaw();
    armed_ = !stable_;
    return err;
}

bool Button::readRaw() const
{
    const int level = gpio_get_level(pin_);
    return activeLow_ ? (level == 0) : (level == 1);
}

Button::Event Button::update(int64_t nowMs)
{
    const bool raw = readRaw();
    if (raw != lastRaw_) {
        lastRaw_ = raw;
        lastChangeMs_ = nowMs;
    }

    if (raw != stable_ && (nowMs - lastChangeMs_) >= kDebounceMs) {
        stable_ = raw;
        if (stable_) {
            pressStartMs_ = nowMs;
            longFired_ = false;
            return armed_ ? Event::Pressed : Event::None;
        }
        const bool wasArmed = armed_;
        armed_ = true;
        return wasArmed ? Event::Released : Event::None;
    }

    if (armed_ && stable_ && !longFired_ && (nowMs - pressStartMs_) >= longPressMs_) {
        longFired_ = true;
        return Event::LongPress;
    }
    return Event::None;
}