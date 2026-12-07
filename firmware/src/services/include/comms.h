#pragma once
#include <cstdint>
#include "esp_err.h"

// BLE GATT server (NimBLE), ported from the Arduino prototype's ble_server.cpp.
//
//   Service  3fef7f66-b8a3-4c26-ba26-4aa6442d980b
//     Counter  2807becc-...  read / write / notify   uint32 little-endian stitch count
//     Pause    e085e3fb-...  write                    1 byte: 1 = pause, 0 = resume
//
// The NimBLE host runs in its own task on core 0. Its callbacks never call into
// the app directly: they only post events
class Comms {
public:
    esp_err_t init(const char* deviceName = "Smart_Hook");  // stack + GATT table, no advertising yet

    void enable();    // start advertising, allow connections
    void disable();   // drop the connection and stop advertising

    bool enabled() const;
    bool connected() const;

    // Store the count (served on read) and notify the app if it subscribed.
    void publishCount(uint32_t sessionId, uint32_t count);

    // Store the battery percentage (served on read) and notify app if it subscribed
    void publishBatteryPct(uint8_t pct);

    //for testing, remove when event queue implemented
    struct Handlers {
        void (*onResume)() = nullptr;                  // app wrote 0 to Pause
        void (*onPause)() = nullptr;                   // app wrote 1 to Pause
        void (*onSetCount)(uint32_t count) = nullptr;  // app wrote a count to Counter
        void (*onConnect)() = nullptr;                 // phone connected
        void (*onDisconnect)() = nullptr;              // phone disconnected
    };
    void setHandlers(const Handlers& handlers);              // call before enable()
};
