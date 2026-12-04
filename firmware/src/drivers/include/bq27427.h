#pragma once
#include <cstdint>
#include "esp_err.h"
#include "board/include/i2c_bus.h"

// TI BQ27427 fuel gauge, voltage only.
class Bq27427 {
public:
    static constexpr uint8_t kAddr = 0x55;

    // attach to the bus and check the chip responds
    esp_err_t init(I2cBus& bus);

    // battery voltage in millivolts.
    esp_err_t voltageMv(uint16_t& out);

private:
    // Standard commands (16-bit, little-endian)
    static constexpr uint8_t kCmdControl = 0x00;
    static constexpr uint8_t kCmdVoltage = 0x04;

    // Control() subcommands
    static constexpr uint16_t kSubDeviceType = 0x0001;
    static constexpr uint16_t kExpectedDeviceType = 0x0427;  // TODO: confirm against the TRM

    // Plausible range for a single Li-ion/LiPo cell; anything outside is a bad read.
    static constexpr uint16_t kMinValidMv = 2500; //2.5 V
    static constexpr uint16_t kMaxValidMv = 4500; //4.5 V

    esp_err_t readWord(uint8_t cmd, uint16_t& out);
    esp_err_t controlRead(uint16_t subcommand, uint16_t& out);

    I2cDevice dev_;
};