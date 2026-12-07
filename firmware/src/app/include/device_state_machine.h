// device_state_machine.h
// Device state machine: decides what the hook does in each state and reacts to
// events from the app queue. Runs entirely on the app loop's task.
//
//   Boot -> Idle -> Advertising -> Connected
//   any running state -> Shutdown -> Off (deep sleep; PWR held 2 s wakes into Boot)
//
// Stitches are counted only in Connected, and only while not paused.

#pragma once

#include <cstdint>

#include "common/include/queue_events.h"
#include "services/include/comms.h"
#include "services/include/power.h"
#include "services/include/ui.h"

enum class State : uint8_t { Boot, Idle, Advertising, Connected, Shutdown, Off };

class DeviceStateMachine {
public:
    DeviceStateMachine(Ui& ui, Comms& comms, Power& power)
        : ui_(ui), comms_(comms), power_(power) {}

    // Runs the device: begin(), then the app loop. Never returns.
    [[noreturn]] void run(bool haveBattery);
    
    void begin();                         // call once, after all services are initialised
    void handle(const app_event_t& e);    // call for every event from the app queue
    void tick(int64_t nowMs);             // call every loop pass: timeouts

    State state() const { return state_; }

private:
    static constexpr uint32_t kWakeHoldMs           = 2000;            // PWR hold needed to wake from Off
    static constexpr int64_t  kAdvertisingTimeoutMs = 3 * 60 * 1000;   // back to Idle if nobody connects
    static constexpr int64_t  kShutdownFlushMs      = 500;             // time for the final count to go out

    void transition(State next);
    void onExit(State s);
    void onEnter(State s);
    static bool isRunning(State s);       // Idle, Advertising or Connected

    void setPaused(bool paused);          // starts/stops motion
    void sendCount();                     // current total to the phone

    Ui&    ui_;
    Comms& comms_;
    Power& power_;

    State   state_     = State::Boot;
    int64_t enteredMs_ = 0;               // when the current state was entered
    bool    paused_    = true;            // not counting until Connected
};