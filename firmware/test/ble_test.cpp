// Standalone BLE test: only the Comms service runs (no event queue, no state machine).
// Build/flash with:  pio run -e ble_test -t upload -t monitor
//
// Behaviour:
//   - Advertises as "Smart_Hook_Test" (same service/characteristic UUIDs as the real firmware)
//   - Write 0x00 to Pause  -> fake stitch every second, notified on Counter
//   - Write 0x01 to Pause  -> stops counting
//   - Write 4 bytes to Counter (uint32 little-endian) -> sets the count
//   - Read Counter         -> current count


#include <atomic>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "nvs_flash.h"

#include "services/include/comms.h"

static const char* TAG = "ble_test";

// Shared between the NimBLE task (handlers) and the test loop
static std::atomic<bool> s_counting{false};
static std::atomic<uint32_t> s_count{0};
static std::atomic<bool> s_countChanged{false};

// ---- RX: handlers run in the NimBLE task, so they only log and set flags

static void onResume()
{
    s_counting = true;
    ESP_LOGI(TAG, "RX  Pause=0 (resume) -> counting");
}

static void onPause()
{
    s_counting = false;
    ESP_LOGI(TAG, "RX  Pause=1 (pause) -> stopped");
}

static void onSetCount(uint32_t count)
{
    s_count = count;
    s_countChanged = true;  // loop echoes it back to the app
    ESP_LOGI(TAG, "RX  Counter write -> count = %lu", (unsigned long)count);
}


extern "C" void app_main()
{
    ESP_LOGI(TAG, "===== BLE TEST BUILD =====");

    // NimBLE needs NVS (RF calibration data)
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    static Comms comms;
    ESP_ERROR_CHECK(comms.init("Smart_Hook"));

    Comms::Handlers handlers;
    handlers.onResume = onResume;
    handlers.onPause = onPause;
    handlers.onSetCount = onSetCount;
    comms.setHandlers(handlers);

    comms.enable(); // for the test, enable for bluetooth is immediately turned on, but should theoretically be from button press

    bool wasConnected = false;

    //battery percentage -- only changes if different
    static uint8_t lastBatPct = 0;
    uint8_t pct = 100;


    for (;;) {
        // ---- Connection changes
        const bool connected = comms.connected();
        if (connected != wasConnected) {
            ESP_LOGI(TAG, "%s", connected ? "CONNECTED" : "DISCONNECTED (advertising again)");
            wasConnected = connected;
            if (!connected) {
                s_counting = false;
            }
        }

        // ---- TX: echo an app-set count, then fake one stitch per second while counting
        if (s_countChanged.exchange(false)) {
            comms.publishCount(0, s_count);
        }
        if (s_counting) {
            const uint32_t count = ++s_count;
            comms.publishCount(0, count);
            ESP_LOGI(TAG, "TX  count = %lu", (unsigned long)count);
        }
        if(connected){
            //testing battery percentage
            pct = (pct == 0) ? 100 : pct - 1; // in the real code, it should 
            comms.publishBatteryPct(pct); 
            ESP_LOGI(TAG, "TX  battery = %u%%", pct);
        }
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
}

/*  TEST FLOW 

(using nRFConnect)

1. Scan and connect to Smart_Hook_Test. You should see your service 3fef7f66-… with Counter and Pause in it.
2. On Counter (2807becc-…), tap the subscribe (notify) button.
3. Write 00 to Pause (e085e3fb-…). The count should go up by 1 every second in both the app and the serial monitor (TX count = …).
4. Write 01 to Pause. Counting stops (RX Pause=1 (pause)).
5. Write 64000000 to Counter. That's 100 as a little-endian uint32, so the count jumps to 100.
6. Read Counter. It returns the current count.
7. Disconnect. The log shows DISCONNECTED (advertising again), and you can reconnect straight away.

*/