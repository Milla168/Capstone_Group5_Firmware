// queue_events.h
// Events posted to the app queue. Producers (the motion task for now) only post;
// the app loop (main.cpp for bring-up) is the only reader.
// Other events (buttons, BLE, battery) get added here with their services.

#pragma once

#include <stdint.h>
#include <stdbool.h>

typedef enum {
    EVT_STITCH,
    EVT_BATT_UPDATE,
} app_event_type_t;

// Payload of EVT_STITCH
typedef struct {
    float    prob;   // model output for the window that triggered the count, [0, 1]
    uint32_t t_ms;   // ms since motion_start()
} stitch_result_t;

// Payload of EVT_BATT_UPDATE
typedef struct {
    uint8_t pct;        // state of charge, 0..100
    bool    low;        // gauge SOC1 flag
    bool    critical;   // gauge SOCF flag
} batt_update_t;

typedef struct {
    app_event_type_t type;
    union {                      // each event type adds its own payload here
        stitch_result_t stitch;
        batt_update_t   batt;
    } data;
} app_event_t;