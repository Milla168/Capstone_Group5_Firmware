#pragma once
#include <cstdint>
#include "esp_err.h"
#include "board/include/i2c_bus.h"

// TI BQ27427 fuel gauge, voltage only.
class Bq27427 {
public:
    static constexpr uint8_t kAddr = 0x55;
    // Flags() bits
    static constexpr uint16_t kFlagDsg       = 1 << 0;
    static constexpr uint16_t kFlagSocf      = 1 << 1;
    static constexpr uint16_t kFlagSoc1      = 1 << 2;
    static constexpr uint16_t kFlagBatDet    = 1 << 3;
    static constexpr uint16_t kFlagCfgUpMode = 1 << 4;
    static constexpr uint16_t kFlagItpor     = 1 << 5;
    static constexpr uint16_t kFlagFc        = 1 << 9;

    esp_err_t stateOfCharge(uint8_t& pct);   // 0..100 %
    esp_err_t flags(uint16_t& out);

    // Writes the cell configuration if the gauge lost it (ITPOR set). Takes a few seconds.
    esp_err_t configureIfNeeded();

    void debugDumpBlock(uint8_t subclass); //TEMP

    // attach to the bus and check the chip responds
    esp_err_t init(I2cBus& bus);

    // battery voltage in millivolts.
    esp_err_t voltageMv(uint16_t& out);

private:
    static constexpr uint8_t kCmdFlags            = 0x06;
    static constexpr uint8_t kCmdSoc              = 0x1C;

    // Extended commands (data memory access)
    static constexpr uint8_t kCmdDataClass        = 0x3E;
    static constexpr uint8_t kCmdDataBlock        = 0x3F;
    static constexpr uint8_t kCmdBlockData        = 0x40;
    static constexpr uint8_t kCmdBlockChecksum    = 0x60;
    static constexpr uint8_t kCmdBlockDataControl = 0x61;

    static constexpr uint16_t kSubChemId       = 0x0008;
    static constexpr uint16_t kSubSetCfgUpdate = 0x0013;
    static constexpr uint16_t kSubSealed       = 0x0020;
    static constexpr uint16_t kSubChemB        = 0x0031;   // 4.2 V chemistry
    static constexpr uint16_t kSubSoftReset    = 0x0042;
    static constexpr uint16_t kUnsealKey       = 0x8000;   // sent twice
    static constexpr uint16_t kExpectedChemId  = 0x1202;

    static constexpr size_t kBlockSize     = 32;
    static constexpr int    kBlockDelayMs  = 5;
    static constexpr int    kPollMs        = 100;
    static constexpr int    kPollTimeoutMs = 3000;

    esp_err_t controlWrite(uint16_t subcommand);
    esp_err_t unseal();
    esp_err_t seal();
    esp_err_t enterConfigUpdate();
    esp_err_t exitConfigUpdate();
    esp_err_t writeDataMemory(uint8_t subclass, uint8_t offset, const uint8_t* bytes, size_t len);
    esp_err_t selectBlock(uint8_t subclass, uint8_t block);   
    esp_err_t waitCfgUpdate(bool want);     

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