#pragma once
#include <cstdint>
#include "driver/gpio.h"

// Polled, debounced button. Call update() every super-loop pass.
class Button {
public:
    enum class Event { None, Pressed, Released, LongPress };

    explicit Button(gpio_num_t pin, bool activeLow = true, uint32_t longPressMs = 2000);

    esp_err_t init();
    Event update(int64_t nowMs);
    bool isPressed() const { return stable_; }

private:
    static constexpr uint32_t kDebounceMs = 30;

    bool readRaw() const;

    gpio_num_t pin_;
    bool activeLow_;
    uint32_t longPressMs_;

    bool stable_ = false;
    bool lastRaw_ = false;
    int64_t lastChangeMs_ = 0;
    int64_t pressStartMs_ = 0;
    bool longFired_ = false;
    // A press already in progress at init (e.g. the PWR hold that woke us
    // from deep sleep) is ignored until the button is released.
    bool armed_ = false;
};