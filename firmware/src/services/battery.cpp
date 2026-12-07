#include "services/include/battery.h"

#include "esp_check.h"
#include "esp_log.h"
#include "freertos/task.h"

#include "common/include/queue_events.h"
#include "drivers/include/bq27427.h"

static const char* TAG = "battery";

// The gauge must not get standard commands more than twice per second.
constexpr int GAUGE_CMD_GAP_MS = 500;

static Bq27427           s_gauge;
static QueueHandle_t     s_app_queue = nullptr;
static battery_reading_t s_last      = {};

esp_err_t battery_init(I2cBus& bus, QueueHandle_t app_queue)
{
    ESP_RETURN_ON_FALSE(app_queue, ESP_ERR_INVALID_ARG, TAG, "no app queue");
    s_app_queue = app_queue;
    ESP_RETURN_ON_ERROR(s_gauge.init(bus), TAG, "gauge init");
    
    return s_gauge.configureIfNeeded();
    // s_gauge.debugReset();        // TEMPORARY
    // const esp_err_t err = s_gauge.configureIfNeeded();
    // s_gauge.debugDump();         // TEMPORARY
    // s_gauge.debugDumpBlock(82);  // TEMPORARY
    // s_gauge.debugDumpBlock(109); // TEMPORARY
    // return err;
}

void battery_poll()
{
    uint8_t pct = 0;
    esp_err_t err = s_gauge.stateOfCharge(pct);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "soc read failed (%s), keeping %u %%", esp_err_to_name(err), s_last.pct);
        return;
    }
    s_last.pct   = pct;
    s_last.valid = true;

    vTaskDelay(pdMS_TO_TICKS(GAUGE_CMD_GAP_MS));
    uint16_t v = 0;
    if (s_gauge.voltageMv(v) == ESP_OK) s_last.mv = v;

    vTaskDelay(pdMS_TO_TICKS(GAUGE_CMD_GAP_MS));
    if (s_gauge.flags(v) == ESP_OK) {
        s_last.flags = v;
        // Use the gauge's flags, not our own comparison: the gauge applies the hysteresis.
        const bool low      = (v & Bq27427::kFlagSoc1) != 0;
        const bool critical = (v & Bq27427::kFlagSocf) != 0;
        if (low != s_last.low) {
            ESP_LOGW(TAG, "low battery %s at %u %%", low ? "set" : "cleared", pct);
        }
        if (critical != s_last.critical) {
            ESP_LOGW(TAG, "critical battery %s at %u %%", critical ? "set" : "cleared", pct);
        }
        s_last.low      = low;
        s_last.critical = critical;
    }

    ESP_LOGI(TAG, "SOC %u %%, %u mV, flags 0x%04x, low=%d, critical=%d",
            pct, s_last.mv, s_last.flags, s_last.low, s_last.critical);

    app_event_t ev = {};
    ev.type          = EVT_BATT_UPDATE;

    ev.data.batt.pct = pct;
    ev.data.batt.low      = s_last.low;
    ev.data.batt.critical = s_last.critical;

    if (xQueueSend(s_app_queue, &ev, 0) != pdTRUE) {
        ESP_LOGW(TAG, "app queue full, battery event dropped");
    }
}

battery_reading_t battery_get_last()
{
    return s_last;
}

bool battery_is_low()
{
    return s_last.low;
}

bool battery_is_critical()
{
    return s_last.critical;
}