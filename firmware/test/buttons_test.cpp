// Standalone button test: only the Button and Led drivers run (no state machine, no queue).
// Build/flash with:  pio run -e btn_test -t upload -t monitor
//
// What it shows on the serial monitor, per button:
//   - every debounced PRESSED / RELEASED, with how long it was held
//   - LONG PRESS when the hold threshold is reached (PWR 2 s, BLE 5 s)
//   - how many raw edges (bounces) the debounce filtered out for each press
// LEDs: each LED is on while its button is held, and flashes 3 times on a long press.


#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"

#include "board/include/pins.h"      // adjust paths/names to your project
#include "drivers/include/button.h"
#include "drivers/include/led.h"
#include "esp_timer.h"

static const char* TAG = "btn_test";

namespace {

constexpr TickType_t kLoopPeriod = pdMS_TO_TICKS(10);  // poll faster than the 30 ms debounce
constexpr int64_t kFlashMs = 100;                      // long-press flash on/off time
constexpr int kFlashCount = 3;

struct TestButton {
    const char* name;
    gpio_num_t pin;
    Button& button;
    Led& led;

    // Bookkeeping for the log
    bool lastRaw = false;
    int rawEdges = 0;          // raw level changes since the last release (a clean press = 2)
    int64_t pressStartMs = 0;
    int64_t flashUntilMs = 0;  // > now while the long-press flash is running

    bool rawPressed() const { return gpio_get_level(pin) == 0; }  // active low
};

void poll(TestButton& b, int64_t now)
{
    // ---- Raw level: count edges so we can see how much the button bounces
    const bool raw = b.rawPressed();
    if (raw != b.lastRaw) {
        b.lastRaw = raw;
        b.rawEdges++;
    }

    // ---- Debounced events from the driver
    switch (b.button.update(now)) {
    case Button::Event::Pressed:
        b.pressStartMs = now;
        ESP_LOGI(TAG, "%s PRESSED", b.name);
        break;

    case Button::Event::LongPress:
        ESP_LOGI(TAG, "%s LONG PRESS after %lld ms", b.name, (long long)(now - b.pressStartMs));
        b.flashUntilMs = now + 2 * kFlashMs * kFlashCount;
        break;

    case Button::Event::Released:
        ESP_LOGI(TAG, "%s RELEASED after %lld ms (%d raw edges, %d filtered as bounce)",
                 b.name, (long long)(now - b.pressStartMs), b.rawEdges, b.rawEdges - 2);
        b.rawEdges = 0;
        break;

    case Button::Event::None:
        break;
    }

    // ---- LED: flash after a long press, otherwise mirror the button
    if (now < b.flashUntilMs) {
        const int64_t left = b.flashUntilMs - now;
        b.led.set((left / kFlashMs) % 2 == 1);
    } else {
        b.led.set(b.button.isPressed());
    }
}

}  // namespace

extern "C" void app_main()
{
    ESP_LOGI(TAG, "===== BUTTON TEST BUILD =====");

    static Button pwrBtn(PIN_PWR_BUTTON, true, 2000);
    static Button bleBtn(PIN_BT_BUTTON, true, 2000);
    static Led pwrLed;
    static Led bleLed;

    ESP_ERROR_CHECK(pwrBtn.init());
    ESP_ERROR_CHECK(bleBtn.init());
    ESP_ERROR_CHECK(pwrLed.init(PIN_PWR_STATUS_LED));
    ESP_ERROR_CHECK(bleLed.init(PIN_BT_STATUS_LED));

    static TestButton buttons[] = {
        {"PWR", PIN_PWR_BUTTON, pwrBtn, pwrLed},
        {"BLE", PIN_PWR_BUTTON, bleBtn, bleLed},
    };

    // Starting levels: both should read "released". "pressed" here means a wiring/pull-up problem,
    // or the button really is held (the driver then ignores it until it's released).
    for (auto& b : buttons) {
        b.lastRaw = b.rawPressed();
        ESP_LOGI(TAG, "%s on GPIO%d reads %s at boot", b.name, b.pin,
                 b.lastRaw ? "PRESSED (check wiring)" : "released");
    }
    ESP_LOGI(TAG, "Press, hold and release each button. PWR long press = 2 s, BLE = 2 s.");

    for (;;) {
        const int64_t now = esp_timer_get_time() / 1000;  // ms since boot
        for (auto& b : buttons) {
            poll(b, now);
        }
        vTaskDelay(kLoopPeriod);
    }
}
