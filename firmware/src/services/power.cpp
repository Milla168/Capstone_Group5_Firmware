#include "services/include/power.h"
#include "board/include/pins.h"

#include "esp_log.h"
#include "esp_sleep.h"
#include "esp_task_wdt.h"
#include "driver/gpio.h"
#include "driver/rtc_io.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char* TAG = "power";

void Power::init(){
    reason_ = esp_reset_reason();
    ESP_LOGI(TAG, "reset reason %d", reason_);
    if (wasWatchdogReset()) {
        ESP_LOGW(TAG, "restarted by watchdog");
    }
    esp_task_wdt_add(nullptr);   // the super loop must call feedWatchdog() every pass
}

bool Power::wasWatchdogReset() const{
    return reason_ == ESP_RST_TASK_WDT || reason_ == ESP_RST_INT_WDT || reason_ == ESP_RST_WDT;
}

bool Power::wakeButtonHeld(uint32_t ms){
    // After an ext0 wake the pin still belongs to the RTC domain: hand it back to digital GPIO
    rtc_gpio_deinit(PIN_PWR_BUTTON);
    gpio_set_direction(PIN_PWR_BUTTON, GPIO_MODE_INPUT);
    gpio_pullup_en(PIN_PWR_BUTTON);

    for (uint32_t waited = 0; waited < ms; waited += 20) {
        if (gpio_get_level(PIN_PWR_BUTTON) != 0) {   // released early
            return false;
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
    return true;
}

void Power::enterDeepSleep(){
    // The user is usually still holding PWR from the 2 s shutdown press. Sleeping now would
    // wake immediately (ext0 wakes on "pressed"), so wait for the release first.
    for (uint32_t waited = 0; gpio_get_level(PIN_PWR_BUTTON) == 0 && waited < kReleaseTimeoutMs;
         waited += 20) {
        feedWatchdog();
        vTaskDelay(pdMS_TO_TICKS(20));
    }

    ESP_LOGI(TAG, "entering deep sleep (IMU left running)");

    rtc_gpio_pullup_en(PIN_PWR_BUTTON);
    rtc_gpio_pulldown_dis(PIN_PWR_BUTTON);
    esp_sleep_enable_ext0_wakeup(PIN_PWR_BUTTON, 0);   // wake when PWR pressed (low)
    esp_deep_sleep_start();
}

void Power::feedWatchdog() { esp_task_wdt_reset(); }