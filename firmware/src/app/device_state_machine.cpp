#include "app/include/device_state_machine.h"
#include "esp_timer.h"
#include "services/include/motion.h"
#include "app/include/stitch_session.h"
#include "common/include/queue_events.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "common/include/app_config.h"
#include "common/include/app_queue.h"
#include "services/include/battery.h"

static const char* TAG = "fsm";
static int64_t now_ms() { return esp_timer_get_time() / 1000; }
constexpr int APP_LOOP_PERIOD_MS = 20;   // button polling and LED blink resolution

static const char* name(State s)
{
    switch (s) {
    case State::Boot:        return "BOOT";
    case State::Idle:        return "IDLE";
    case State::Advertising: return "ADVERTISING";
    case State::Connected:   return "CONNECTED";
    case State::Shutdown:    return "SHUTDOWN";
    case State::Off:         return "OFF";
    }
    return "?";
}

// ================================================================= BOOT

void DeviceStateMachine::begin()
{
    state_ = State::Boot;
    enteredMs_ = now_ms();
    ui_.setMode(UiMode::Boot);  // power LED on

    // Woken from Off by the PWR button: only stay on if it's held for 2 s
    if (power_.resetReason() == ESP_RST_DEEPSLEEP && !power_.wakeButtonHeld(kWakeHoldMs)) {
        ESP_LOGI(TAG, "PWR not held long enough, back to sleep");
        transition(State::Off);
        return;
    }

    // cold power on
    if (power_.resetReason() != ESP_RST_DEEPSLEEP) {
        ESP_LOGI(TAG, "cold boot, sleeping until PWR is pressed");
        transition(State::Off);
        return;
    }

    transition(State::Idle);  // "init done"
}

// ================================================================= events

void DeviceStateMachine::handle(const app_event_t& e)
{

    if (e.type == EVT_APP_SET_COUNT && state_ != State::Connected) {
    ESP_LOGW(TAG, "set count %lu ignored in %s, internal=%lu",
                (unsigned long)e.data.set_count.count, name(state_),
                (unsigned long)session_get_total());
    }

    // ---- Applies to every Running state (Idle, Advertising, Connected)
    if (isRunning(state_)) {
        if (e.type == EVT_PWR_LONG_PRESS) {
            ESP_LOGI(TAG, "PWR pressed");
            transition(State::Shutdown);
            return;
        }
        if (e.type == EVT_BATT_UPDATE) {
            comms_.publishBatteryPct(e.data.batt.pct);   // stored for reads; notifies if a phone is subscribed
            if (e.data.batt.critical) {
                transition(State::Shutdown);
            }
            return;
        }
    }

    // ---- Per-state
    switch (state_) {
    case State::Idle:
        if (e.type == EVT_BLE_LONG_PRESS) {
            transition(State::Advertising);
        }
        break;

    case State::Advertising:
        if (e.type == EVT_BLE_CONNECTED) {
            transition(State::Connected);
        }
        break;

    case State::Connected:
        switch (e.type) {
        case EVT_BLE_DISCONNECTED:
            transition(State::Advertising);  // give the phone a chance to reconnect
            break;

        case EVT_STITCH:
            if (!paused_) {
                const uint32_t total = session_add_stitch();
                ESP_LOGI(TAG, "STITCH total=%lu prob=%.3f t=%lu ms", (unsigned long)total,
                         e.data.stitch.prob, (unsigned long)e.data.stitch.t_ms);
                sendCount();
            }
            break;

        case EVT_APP_PAUSE:
            setPaused(true);
            break;

        case EVT_APP_RESUME:
            setPaused(false);
            break;

        case EVT_APP_SET_COUNT:
            ESP_LOGI(TAG, "set count from app: internal=%lu -> %lu%s",
                     (unsigned long)session_get_total(),
                     (unsigned long)e.data.set_count.count, paused_ ? " (paused)" : "");
            session_set_count(e.data.set_count.count);
            sendCount();
            break;

        default:
            break;
        }
        break;

    case State::Boot:
    case State::Shutdown:
    case State::Off:
        break;  // nothing handled
    }
}

void DeviceStateMachine::tick(int64_t nowMs)
{
    const int64_t inState = nowMs - enteredMs_;

    switch (state_) {
    case State::Advertising:
        if (inState >= kAdvertisingTimeoutMs) {
            ESP_LOGI(TAG, "no connection after 3 min");
            transition(State::Idle);
        }
        break;

    case State::Shutdown:
        // "Final count sent": give the notification time to go out, then power off.
        // TODO: wait for BLE_GAP_EVENT_NOTIFY_TX instead of a fixed delay if needed.
        if (inState >= kShutdownFlushMs) {
            transition(State::Off);
        }
        break;

    default:
        break;
    }
}

// ================================================================= transitions

void DeviceStateMachine::transition(State next)
{
    if (next == state_) return;
    ESP_LOGI(TAG, "%s -> %s", name(state_), name(next));

    onExit(state_);
    state_ = next;
    enteredMs_ = now_ms();
    onEnter(next);
}

void DeviceStateMachine::onExit(State s)
{
    if (s == State::Connected) {
        motion_stop();  // stop sampling as soon as we leave Connected
    }
}

void DeviceStateMachine::onEnter(State s)
{
    switch (s) {
    case State::Idle:
        // BLE off, IMU idle, inference off
        comms_.disable();
        motion_stop();;
        ui_.setMode(UiMode::Idle);
        break;

    case State::Advertising:
        // Advertising (3 min timeout in tick), IMU idle, inference off
        motion_stop();;
        comms_.enable();
        ui_.setMode(UiMode::Advertising);
        break;

    case State::Connected:
        // Connected + notifying, IMU INT starts sampling and detection
        ui_.setMode(UiMode::Connected);
        sendCount();       // app sees the current count straight away
        setPaused(false);  // counting starts on connect, as in the prototype
        break;

    case State::Shutdown:
        // Send the final count, then Off after kShutdownFlushMs (tick)
        motion_stop();;
        ui_.setMode(UiMode::Off);
        sendCount();  // only goes out if a phone is connected and subscribed
        // TODO: persist the count if it should survive Off: session_.save();
        break;

    case State::Off:
        comms_.disable();
        motion_stop();;
        ui_.setMode(UiMode::Off);
        power_.enterDeepSleep();  // does not return; PWR press wakes into Boot

    case State::Boot:
        break;
    }
}

// ================================================================= helpers

bool DeviceStateMachine::isRunning(State s)
{
    return s == State::Idle || s == State::Advertising || s == State::Connected;
}

void DeviceStateMachine::setPaused(bool paused)
{
    paused_ = paused;
    if (paused_) motion_stop(); else motion_start();  // Inference/Motion handle the IMU INT and sampling
    ESP_LOGI(TAG, "counting %s, internal count=%lu", paused_ ? "paused" : "running",
             (unsigned long)session_get_total());
}

void DeviceStateMachine::sendCount()
{
    const uint32_t total = session_get_total();
    ESP_LOGI(TAG, "send count=%lu (%s)", (unsigned long)total, name(state_));
    comms_.publishCount(0, total);   // 0 = no session ID yet; Comms ignores it
}
