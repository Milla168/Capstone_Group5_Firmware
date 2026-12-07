#pragma once
#include <cstdint>
#include "esp_system.h"

// Reset reason, wake-from-Off check, deep sleep and the task watchdog.
class Power {
public:
    void init();   // reads the reset reason, subscribes the super loop to the watchdog

    esp_reset_reason_t resetReason() const { return reason_; }
    bool wasWatchdogReset() const;

    // After a deep-sleep wake: true if PWR stays held for `ms`.
    bool wakeButtonHeld(uint32_t ms);

    [[noreturn]] void enterDeepSleep();   // waits for PWR release, then sleeps until PWR is pressed
    void feedWatchdog();

private:
    static constexpr uint32_t kReleaseTimeoutMs = 10000;  // stop waiting for release after this

    esp_reset_reason_t reason_ = ESP_RST_UNKNOWN;
};