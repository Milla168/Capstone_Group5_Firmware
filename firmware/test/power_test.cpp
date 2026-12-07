// Standalone power test: Power service + PWR button + power LED only.
// Build/flash with:  pio run -e power_test -t upload -t monitor
//
//   Cold start (flash / USB plugged in)  -> straight to deep sleep          ("OFF")
//   Hold PWR 2 s                          -> wakes, power LED on, logs "I am on" every second
//   Tap PWR (< 2 s)                       -> wakes briefly, goes back to sleep, LED stays off
//   Hold PWR 2 s while on                 -> LED off, waits for release, deep sleep
//
// Test cases to try:
//   1. Flash the board: log shows the cold start and "going to sleep"; LED off; no more logs.
//   2. Tap PWR: "press too short" then back to sleep; LED never comes on.
//   3. Hold PWR 2 s: LED on, "I am on" logs start, cycle number goes up by 1.
//   4. Hold PWR 2 s while on, KEEP holding a few more seconds: logs stop, LED off, and it must
//      NOT turn back on when you finally release.
//   5. Repeat 3 and 4 a few times: the cycle number should count up with no unexpected resets.

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "board/include/pins.h"        // adjust paths/names to your project
#include "drivers/include/button.h"
#include "drivers/include/led.h"
#include "services/include/power.h"

static const char* TAG = "power_test";

// Survives deep sleep (not a power-on or flash, which reset it to 0)
RTC_DATA_ATTR static uint32_t s_onCycles = 0;

namespace {

constexpr uint32_t kWakeHoldMs = 2000;
constexpr int64_t kLogPeriodMs = 1000;

const char* reasonName(esp_reset_reason_t r)
{
    switch (r) {
    case ESP_RST_POWERON:   return "power-on";
    case ESP_RST_DEEPSLEEP: return "wake from deep sleep";
    case ESP_RST_BROWNOUT:  return "brownout";
    case ESP_RST_TASK_WDT:
    case ESP_RST_INT_WDT:
    case ESP_RST_WDT:       return "watchdog";
    case ESP_RST_PANIC:     return "crash (panic)";
    case ESP_RST_SW:        return "software reset";
    default:                return "other";
    }
}

[[noreturn]] void sleepNow(Power& power, const char* why)
{
    ESP_LOGI(TAG, "%s -> going to sleep (OFF)", why);
    vTaskDelay(pdMS_TO_TICKS(50));  // let the log line finish printing before the chip stops
    power.enterDeepSleep();         // waits for PWR release, then sleeps until PWR is pressed
}

}  // namespace

extern "C" void app_main()
{
    ESP_LOGI(TAG, "===== POWER TEST BUILD =====");

    static Power power;
    static Button pwrBtn(PIN_PWR_BUTTON, true, 2000);
    static Led pwrLed;

    power.init();
    ESP_ERROR_CHECK(pwrLed.init(PIN_PWR_STATUS_LED));

    const esp_reset_reason_t reason = power.resetReason();
    ESP_LOGI(TAG, "started by: %s", reasonName(reason));

    // ---- OFF -> BOOT: only a wake from deep sleep with a 2 s hold turns the device on
    if (reason != ESP_RST_DEEPSLEEP) {
        sleepNow(power, "cold start");
    }
    if (!power.wakeButtonHeld(kWakeHoldMs)) {
        sleepNow(power, "press too short");
    }

    // ---- ON
    s_onCycles++;
    pwrLed.set(true);
    ESP_ERROR_CHECK(pwrBtn.init());  // the wake press is still held: ignored until released
    ESP_LOGI(TAG, "turned ON (cycle %lu)", (unsigned long)s_onCycles);

    const int64_t onSinceMs = esp_timer_get_time() / 1000;
    int64_t lastLogMs = onSinceMs;

    for (;;) {
        power.feedWatchdog();
        const int64_t now = esp_timer_get_time() / 1000;

        if (pwrBtn.update(now) == Button::Event::LongPress) {
            pwrLed.set(false);
            sleepNow(power, "PWR long press");
        }

        if (now - lastLogMs >= kLogPeriodMs) {
            lastLogMs = now;
            ESP_LOGI(TAG, "I am on (cycle %lu, on for %lld s)",
                     (unsigned long)s_onCycles, (long long)((now - onSinceMs) / 1000));
        }

        vTaskDelay(pdMS_TO_TICKS(20));
    }
}