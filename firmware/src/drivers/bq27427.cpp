#include "drivers/include/bq27427.h"

#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <cstring>

static const char* TAG = "bq27427";

namespace {

// Data memory subclasses
constexpr uint8_t kClassDischarge = 49;
constexpr uint8_t kClassCurrent   = 81;
constexpr uint8_t kClassState     = 82;

struct DmEntry {
    const char* name;
    uint8_t     subclass;
    uint8_t     offset;
    uint8_t     size;    // 1 or 2 bytes
    uint16_t    value;   // 2-byte values are written MSB first
};

// 1S 18650, 2600 mAh, 4.2 V
const DmEntry kConfig[] = {
    {"Design Capacity",       kClassState,     6,  2, 2600},   // mAh
    {"Design Energy",         kClassState,     8,  2, 9620},   // mWh
    {"Terminate Voltage",     kClassState,     10, 2, 3400},   // mV, SoC = 0 % here
    {"Load Select/Mode",      kClassState,     5,  1, 0x01},   // constant current
    {"Taper Rate",            kClassState,     21, 2, 325},
    {"Dsg Current Threshold", kClassCurrent,   0,  2, 433},
    {"Chg Current Threshold", kClassCurrent,   2,  2, 260},
    {"Quit Current",          kClassCurrent,   4,  2, 650},
    {"SOC1 Set",              kClassDischarge, 0,  1, 30},     // %
    {"SOC1 Clear",            kClassDischarge, 1,  1, 35},
    {"SOCF Set",              kClassDischarge, 2,  1, 5},
    {"SOCF Clear",            kClassDischarge, 3,  1, 10},
    // Taper Voltage is not written: CHEM_B already sets it to 4100 mV (subclass 109, offset 8).
    // State offset 29 is NOT Taper Voltage on this part; writing there zeroes FullChargeCapacity.
};

}  // namespace

esp_err_t Bq27427::init(I2cBus& bus)
{
    ESP_RETURN_ON_ERROR(dev_.attach(bus, kAddr), TAG, "attach");

    // Identity check: the fuel gauge attaches to the i2c bus at 0x55, then checks if the device type returned is the expected type
    // note: if there is a device type mismatch, it triggers a warning (not error)
    uint16_t type = 0;
    ESP_RETURN_ON_ERROR(controlRead(kSubDeviceType, type), TAG, "no response at 0x%02X", kAddr);
    if (type != kExpectedDeviceType) {
        ESP_LOGW(TAG, "device type 0x%04X (expected 0x%04X)", type, kExpectedDeviceType);
    }

    uint16_t mv = 0;
    ESP_RETURN_ON_ERROR(voltageMv(mv), TAG, "first voltage read");
    ESP_LOGI(TAG, "battery %u mV", mv);
    return ESP_OK;
}

// gets the voltage reading
esp_err_t Bq27427::voltageMv(uint16_t& out)
{
    uint16_t mv = 0;
    ESP_RETURN_ON_ERROR(readWord(kCmdVoltage, mv), TAG, "read voltage");
    if (mv < kMinValidMv || mv > kMaxValidMv) {
        return ESP_ERR_INVALID_RESPONSE;  // glitch or no battery: let the caller skip it
    }
    out = mv;
    return ESP_OK;
}

esp_err_t Bq27427::stateOfCharge(uint8_t& pct)
{
    uint16_t soc = 0;
    ESP_RETURN_ON_ERROR(readWord(kCmdSoc, soc), TAG, "read soc");
    if (soc > 100) {
        return ESP_ERR_INVALID_RESPONSE;
    }
    pct = static_cast<uint8_t>(soc);
    return ESP_OK;
}

esp_err_t Bq27427::flags(uint16_t& out)
{
    return readWord(kCmdFlags, out);
}

// in case we wanna read values other than the voltage
esp_err_t Bq27427::readWord(uint8_t cmd, uint16_t& out)
{
    uint8_t buf[2] = {};
    ESP_RETURN_ON_ERROR(dev_.readRegs(cmd, buf, sizeof(buf)), TAG, "read 0x%02X", cmd);
    out = static_cast<uint16_t>(buf[0] | (buf[1] << 8));
    return ESP_OK;
}

esp_err_t Bq27427::controlRead(uint16_t subcommand, uint16_t& out)
{
    // Write the subcommand to Control(), then read the result back from Control()
    ESP_RETURN_ON_ERROR(controlWrite(subcommand), TAG, "control write");
    vTaskDelay(pdMS_TO_TICKS(2));  // give the gauge time to prepare the response
    return readWord(kCmdControl, out);
}

esp_err_t Bq27427::controlWrite(uint16_t subcommand)
{
    const uint8_t sub[2] = {static_cast<uint8_t>(subcommand & 0xFF),
                            static_cast<uint8_t>(subcommand >> 8)};
    return dev_.writeRegs(kCmdControl, sub, sizeof(sub));
}

esp_err_t Bq27427::unseal()
{
    ESP_RETURN_ON_ERROR(controlWrite(kUnsealKey), TAG, "unseal 1");
    vTaskDelay(pdMS_TO_TICKS(kBlockDelayMs));
    return controlWrite(kUnsealKey);
}

esp_err_t Bq27427::seal()
{
    return controlWrite(kSubSealed);
}

// Poll Flags until CFGUPMODE matches `want`. The bus is free between polls.
esp_err_t Bq27427::waitCfgUpdate(bool want)
{
    for (int waited = 0; waited < kPollTimeoutMs; waited += kPollMs) {
        vTaskDelay(pdMS_TO_TICKS(kPollMs));
        uint16_t f = 0;
        // a failed read is retried: the gauge can NACK while it resets
        if (flags(f) == ESP_OK && ((f & kFlagCfgUpMode) != 0) == want) {
            return ESP_OK;
        }
    }
    return ESP_ERR_TIMEOUT;
}

esp_err_t Bq27427::enterConfigUpdate()
{
    ESP_RETURN_ON_ERROR(controlWrite(kSubSetCfgUpdate), TAG, "SET_CFGUPDATE");
    return waitCfgUpdate(true);
}

esp_err_t Bq27427::exitConfigUpdate()
{
    ESP_RETURN_ON_ERROR(controlWrite(kSubSoftReset), TAG, "SOFT_RESET");
    return waitCfgUpdate(false);
}

esp_err_t Bq27427::selectBlock(uint8_t subclass, uint8_t block)
{
    ESP_RETURN_ON_ERROR(dev_.writeReg(kCmdBlockDataControl, 0x00), TAG, "block data control");
    ESP_RETURN_ON_ERROR(dev_.writeReg(kCmdDataClass, subclass), TAG, "data class");
    ESP_RETURN_ON_ERROR(dev_.writeReg(kCmdDataBlock, block), TAG, "data block");
    vTaskDelay(pdMS_TO_TICKS(kBlockDelayMs));
    return ESP_OK;
}

esp_err_t Bq27427::writeDataMemory(uint8_t subclass, uint8_t offset, const uint8_t* bytes, size_t len)
{
    const uint8_t block = offset / kBlockSize;
    const uint8_t start = offset % kBlockSize;
    if (start + len > kBlockSize) {
        return ESP_ERR_INVALID_SIZE;   // value would cross a block boundary
    }

    uint8_t data[kBlockSize] = {};
    ESP_RETURN_ON_ERROR(selectBlock(subclass, block), TAG, "select block");
    ESP_RETURN_ON_ERROR(dev_.readRegs(kCmdBlockData, data, sizeof(data)), TAG, "read block");
    
    if (len == 2) {
        ESP_LOGI(TAG, "class %u offset %u: was %u", subclass, offset, (data[start] << 8) | data[start + 1]);
    } else {
        ESP_LOGI(TAG, "class %u offset %u: was %u", subclass, offset, data[start]);
    }

    // One byte per transaction: the gauge requires it above 100 kHz.
    for (size_t i = 0; i < len; ++i) {
        data[start + i] = bytes[i];
        ESP_RETURN_ON_ERROR(dev_.writeReg(kCmdBlockData + start + i, bytes[i]), TAG, "write byte");
    }

    uint8_t sum = 0;
    for (size_t i = 0; i < kBlockSize; ++i) {
        sum += data[i];
    }
    ESP_RETURN_ON_ERROR(dev_.writeReg(kCmdBlockChecksum, 255 - sum), TAG, "write checksum");
    vTaskDelay(pdMS_TO_TICKS(kBlockDelayMs));

    uint8_t check[kBlockSize] = {};
    ESP_RETURN_ON_ERROR(selectBlock(subclass, block), TAG, "re-select block");
    ESP_RETURN_ON_ERROR(dev_.readRegs(kCmdBlockData, check, sizeof(check)), TAG, "read back");
    if (memcmp(data, check, kBlockSize) != 0) {
        return ESP_ERR_INVALID_RESPONSE;
    }
    return ESP_OK;
}

esp_err_t Bq27427::configureIfNeeded()
{
    uint16_t f = 0;
    ESP_RETURN_ON_ERROR(flags(f), TAG, "read flags");
    if (!(f & kFlagItpor)) {
        ESP_LOGI(TAG, "already configured (flags 0x%04X)", f);
        return ESP_OK;
    }
    ESP_LOGI(TAG, "ITPOR set (flags 0x%04X), configuring", f);

    ESP_RETURN_ON_ERROR(unseal(), TAG, "unseal");
    ESP_LOGI(TAG, "unsealed");

    ESP_RETURN_ON_ERROR(enterConfigUpdate(), TAG, "enter config update");
    ESP_LOGI(TAG, "in config update mode");

    ESP_RETURN_ON_ERROR(controlWrite(kSubChemB), TAG, "CHEM_B");
    vTaskDelay(pdMS_TO_TICKS(kBlockDelayMs));
    ESP_LOGI(TAG, "chemistry B selected");

    for (const DmEntry& e : kConfig) {
        // data memory is big-endian, unlike the standard commands
        uint8_t bytes[2];
        if (e.size == 2) {
            bytes[0] = static_cast<uint8_t>(e.value >> 8);
            bytes[1] = static_cast<uint8_t>(e.value & 0xFF);
        } else {
            bytes[0] = static_cast<uint8_t>(e.value);
        }
        ESP_RETURN_ON_ERROR(writeDataMemory(e.subclass, e.offset, bytes, e.size), TAG, "write %s", e.name);
        ESP_LOGI(TAG, "%s = %u", e.name, e.value);
    }

    ESP_RETURN_ON_ERROR(exitConfigUpdate(), TAG, "exit config update");
    ESP_LOGI(TAG, "left config update mode");

    ESP_RETURN_ON_ERROR(seal(), TAG, "seal");
    vTaskDelay(pdMS_TO_TICKS(kBlockDelayMs));
    ESP_LOGI(TAG, "sealed");

    uint16_t chem = 0;
    ESP_RETURN_ON_ERROR(controlRead(kSubChemId, chem), TAG, "read CHEM_ID");
    ESP_RETURN_ON_FALSE(chem == kExpectedChemId, ESP_ERR_INVALID_RESPONSE, TAG,
                        "CHEM_ID 0x%04X (expected 0x%04X)", chem, kExpectedChemId);
    ESP_RETURN_ON_ERROR(flags(f), TAG, "read flags");
    ESP_RETURN_ON_FALSE(!(f & kFlagItpor), ESP_ERR_INVALID_STATE, TAG, "ITPOR still set (flags 0x%04X)", f);

    ESP_LOGI(TAG, "configured: CHEM_ID 0x%04X, flags 0x%04X", chem, f);
    return ESP_OK;
}

// TEMPORARY: print the first 32 bytes of a data memory subclass
void Bq27427::debugDumpBlock(uint8_t subclass)
{
    uint8_t d[kBlockSize] = {};
    if (unseal() != ESP_OK || selectBlock(subclass, 0) != ESP_OK) return;
    if (dev_.readRegs(kCmdBlockData, d, sizeof(d)) == ESP_OK) {
        ESP_LOGI(TAG, "subclass %u:", subclass);
        ESP_LOG_BUFFER_HEX(TAG, d, sizeof(d));
    }
    seal();
}