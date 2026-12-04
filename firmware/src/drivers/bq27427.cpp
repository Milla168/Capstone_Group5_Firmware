#include "drivers/include/bq27427.h"

#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char* TAG = "bq27427";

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
    const uint8_t sub[2] = {static_cast<uint8_t>(subcommand & 0xFF),
                            static_cast<uint8_t>(subcommand >> 8)};
    ESP_RETURN_ON_ERROR(dev_.writeRegs(kCmdControl, sub, sizeof(sub)), TAG, "control write");
    vTaskDelay(pdMS_TO_TICKS(2));  // give the gauge time to prepare the response
    return readWord(kCmdControl, out);
}