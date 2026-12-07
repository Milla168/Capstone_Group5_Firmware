#pragma once
#include <cstdint>
#include "drivers/include/button.h"
#include "drivers/include/led.h"

enum class UiMode : uint8_t { Off, Boot, Idle, Advertising, Connected };

// User interface: buttons in (posted as events), LEDs out.
class Ui {
public:
    Ui(Button& pwrButton, Button& bleButton, Led& powerLed, Led& bleLed)
        : pwrBtn_(pwrButton), bleBtn_(bleButton), power_(powerLed), ble_(bleLed) {}

    void setMode(UiMode mode);  // LEDs for the current state (called by the state machine)
    void tick(int64_t nowMs);   // every loop pass: poll buttons, drive blinking

private:
    static constexpr int64_t kBlinkPeriodMs = 1000;

    Button& pwrBtn_;
    Button& bleBtn_;
    Led& power_;
    Led& ble_;
    UiMode mode_ = UiMode::Off;
    int64_t modeStartMs_ = 0;
};