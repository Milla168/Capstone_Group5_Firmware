#include "board/include/board_init.h"
#include "board/include/pins.h"
#include "nvs_flash.h"
#include "esp_log.h"
#include "esp_check.h"

namespace board {

static const char* TAG = "board";
static I2cBus    s_i2c;
static I2cDevice s_imu;
static I2cDevice s_fuel_gauge;

I2cBus&    i2c()       { return s_i2c; }
I2cDevice& imu()       { return s_imu; }
I2cDevice& fuelGauge() { return s_fuel_gauge; }

esp_err_t init()
{
    // NVS (used to persist the stitch count on shutdown)
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_RETURN_ON_ERROR(err, TAG, "nvs init");

        ESP_RETURN_ON_ERROR(s_i2c.init(PIN_I2C_SDA, PIN_I2C_SCL, I2C_FREQ_HZ), TAG, "i2c init");

    // Bring-up check: list everything on the bus, then make sure our chips answer.
    s_i2c.scan();
    ESP_RETURN_ON_FALSE(s_i2c.probe(I2C_ADDR_IMU), ESP_ERR_NOT_FOUND, TAG,
                        "IMU not responding at 0x%02X", I2C_ADDR_IMU);
    if (!s_i2c.probe(I2C_ADDR_FUEL_GAUGE)) {
        // The gauge is powered from the battery, so it can be absent on USB-only bring-up.
        ESP_LOGW(TAG, "fuel gauge not responding at 0x%02X", I2C_ADDR_FUEL_GAUGE);
    }

    ESP_RETURN_ON_ERROR(s_imu.attach(s_i2c, I2C_ADDR_IMU), TAG, "add imu");
    ESP_RETURN_ON_ERROR(s_fuel_gauge.attach(s_i2c, I2C_ADDR_FUEL_GAUGE), TAG, "add fuel gauge");

    // TODO: any other board-level setup (e.g. hold unused pins in a low-power state)
    ESP_LOGI(TAG, "board init done");
    return ESP_OK;
}

}  // namespace board