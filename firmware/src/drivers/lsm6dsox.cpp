// lsm6dsox.cpp
// Register values from the LSM6DSOX datasheet (ST DS13121).

#include "drivers/include/lsm6dsox.h"
#include "model/include/model_params.h"
#include "board/include/board_init.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_check.h"
#include "esp_log.h"

static const char* TAG = "lsm6dsox";

namespace {

// ---- Registers ----
constexpr uint8_t REG_WHO_AM_I = 0x0F;
constexpr uint8_t REG_CTRL1_XL = 0x10;   // accel ODR + full scale
constexpr uint8_t REG_CTRL2_G  = 0x11;   // gyro ODR + full scale
constexpr uint8_t REG_CTRL3_C  = 0x12;
constexpr uint8_t REG_CTRL9_XL = 0x18;
constexpr uint8_t REG_OUTX_L_G = 0x22;   // gyro X/Y/Z (0x22-0x27), then accel X/Y/Z (0x28-0x2D)

constexpr uint8_t WHO_AM_I_VALUE = 0x6C;

// ---- CTRL3_C bits ----
constexpr uint8_t CTRL3_SW_RESET = 0x01;
constexpr uint8_t CTRL3_IF_INC   = 0x04;   // auto-increment address on burst reads
constexpr uint8_t CTRL3_BDU      = 0x40;   // don't update output regs mid-read

// ---- CTRL9_XL ----
// 0xE0 is the reset value; bit 1 disables I3C, which ST recommends on an I2C-only bus.
constexpr uint8_t CTRL9_I2C_ONLY = 0xE0 | 0x02;

// ---- Rate and range (must match the prototype / training data) ----
static_assert(ACCEL_RANGE_G == 2 && GYRO_RANGE_DPS == 250 && IMU_ODR_HZ == 104,
              "model_params.h IMU settings changed: update CTRL1_XL/CTRL2_G and the sensitivities");

constexpr uint8_t CTRL1_XL_104HZ_2G    = 0x40 | 0x00;   // ODR 104 Hz | FS ±2 g
constexpr uint8_t CTRL2_G_104HZ_250DPS = 0x40 | 0x00;   // ODR 104 Hz | FS ±250 dps

constexpr float ACCEL_G_PER_LSB  = 0.000061f;   // ±2 g:     0.061 mg/LSB
constexpr float GYRO_DPS_PER_LSB = 0.00875f;    // ±250 dps: 8.75 mdps/LSB

constexpr int RESET_POLL_TRIES = 10;   // reset takes microseconds; 10 ticks is plenty

int16_t le16(const uint8_t* p)
{
    return static_cast<int16_t>(p[0] | (p[1] << 8));
}

}  // namespace

esp_err_t lsm6dsox_init()
{
    I2cDevice& imu = board::imu();

    uint8_t id = 0;
    ESP_RETURN_ON_ERROR(imu.readRegs(REG_WHO_AM_I, &id, 1), TAG, "read WHO_AM_I");
    ESP_RETURN_ON_FALSE(id == WHO_AM_I_VALUE, ESP_ERR_NOT_FOUND, TAG,
                        "WHO_AM_I = 0x%02X, expected 0x%02X", id, WHO_AM_I_VALUE);

    // Soft reset so we start from known registers even after an ESP-only reset.
    ESP_RETURN_ON_ERROR(imu.writeReg(REG_CTRL3_C, CTRL3_SW_RESET), TAG, "sw reset");
    uint8_t ctrl3 = CTRL3_SW_RESET;
    for (int i = 0; i < RESET_POLL_TRIES && (ctrl3 & CTRL3_SW_RESET); ++i) {
        vTaskDelay(1);   // one tick (pdMS_TO_TICKS(1) can round to 0)
        ESP_RETURN_ON_ERROR(imu.readRegs(REG_CTRL3_C, &ctrl3, 1), TAG, "poll reset");
    }
    ESP_RETURN_ON_FALSE(!(ctrl3 & CTRL3_SW_RESET), ESP_ERR_TIMEOUT, TAG, "reset timed out");

    ESP_RETURN_ON_ERROR(imu.writeReg(REG_CTRL3_C, CTRL3_BDU | CTRL3_IF_INC), TAG, "ctrl3");
    ESP_RETURN_ON_ERROR(imu.writeReg(REG_CTRL9_XL, CTRL9_I2C_ONLY), TAG, "ctrl9");
    ESP_RETURN_ON_ERROR(imu.writeReg(REG_CTRL1_XL, CTRL1_XL_104HZ_2G), TAG, "accel cfg");
    ESP_RETURN_ON_ERROR(imu.writeReg(REG_CTRL2_G, CTRL2_G_104HZ_250DPS), TAG, "gyro cfg");

    ESP_LOGI(TAG, "ready: 104 Hz, +/-2 g, +/-250 dps");
    return ESP_OK;
}

esp_err_t lsm6dsox_read(imu_sample_t* out)
{
    uint8_t buf[12];
    esp_err_t err = board::imu().readRegs(REG_OUTX_L_G, buf, sizeof(buf));
    if (err != ESP_OK) {
        return err;
    }

    out->gx = -le16(&buf[0])  * GYRO_DPS_PER_LSB;
    out->gy = -le16(&buf[2])  * GYRO_DPS_PER_LSB;
    out->gz =  le16(&buf[4])  * GYRO_DPS_PER_LSB;
    out->ax = -le16(&buf[6])  * ACCEL_G_PER_LSB;
    out->ay = -le16(&buf[8])  * ACCEL_G_PER_LSB;
    out->az =  le16(&buf[10]) * ACCEL_G_PER_LSB;
    
    // If the IMU is mounted differently than on the prototype that recorded the
    // training data, remap or flip axes here.
    return ESP_OK;
}