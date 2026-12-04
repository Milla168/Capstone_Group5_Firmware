#include "board/include/board_init.h"
#include "board/include/pins.h"
#include "nvs_flash.h"
#include "esp_log.h"
#include "esp_check.h"

namespace board {

static const char* TAG = "board";
static I2cBus s_i2c;

I2cBus& i2c() { return s_i2c; }

esp_err_t init()
{
    // NVS (used to persist the stitch count on shutdown)
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_RETURN_ON_ERROR(err, TAG, "nvs init");

    ESP_RETURN_ON_ERROR(s_i2c.init(PIN_I2C_SDA, PIN_I2C_SCL), TAG, "i2c init");

    // TODO: any other board-level setup (e.g. hold unused pins in a low-power state)
    ESP_LOGI(TAG, "board init done");
    return ESP_OK;
}

}  // namespace board