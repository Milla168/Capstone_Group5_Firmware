// battery.h
// Battery service: owns the fuel gauge. Only this service talks to it.
// All calls are made from the app loop on core 0.

#pragma once

#include <stdint.h>
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "board/include/i2c_bus.h"

typedef struct {
    uint8_t  pct;     // state of charge, 0..100
    uint16_t mv;
    uint16_t flags;   // raw Flags(), see Bq27427::kFlag*
    bool     valid;   // false until the first good read
    bool     low;        // gauge SOC1 flag: sets at 30 %, clears at 35 %
    bool     critical;   // gauge SOCF flag: sets at 5 %, clears at 10 %
} battery_reading_t;

// Call once at boot, before motion_start(). Configures the gauge if it lost its settings.
esp_err_t battery_init(I2cBus& bus, QueueHandle_t app_queue);

// Read the gauge and post EVT_BATT_UPDATE. Call every BATTERY_POLL_PERIOD_MS; blocks ~1 s.
void battery_poll();

battery_reading_t battery_get_last();

// Last stored gauge flags; false until the first good read.
bool battery_is_low();
bool battery_is_critical();