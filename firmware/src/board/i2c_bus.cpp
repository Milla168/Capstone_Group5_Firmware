#include "board/include/i2c_bus.h"
#include <cstring>

esp_err_t I2cBus::init(gpio_num_t sda, gpio_num_t scl, uint32_t hz)
{
    hz_ = hz;
    i2c_master_bus_config_t cfg = {};
    cfg.i2c_port = I2C_NUM_0;
    cfg.sda_io_num = sda;
    cfg.scl_io_num = scl;
    cfg.clk_source = I2C_CLK_SRC_DEFAULT;
    cfg.glitch_ignore_cnt = 7;
    cfg.flags.enable_internal_pullup = false;  // board has external pull-ups
    return i2c_new_master_bus(&cfg, &bus_);
}

esp_err_t I2cBus::addDevice(uint8_t addr, i2c_master_dev_handle_t* out)
{
    i2c_device_config_t dev = {};
    dev.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    dev.device_address = addr;
    dev.scl_speed_hz = hz_;
    return i2c_master_bus_add_device(bus_, &dev, out);
}

esp_err_t I2cDevice::writeReg(uint8_t reg, uint8_t value)
{
    const uint8_t data[2] = {reg, value};
    return i2c_master_transmit(dev_, data, sizeof(data), kTimeoutMs);
}

esp_err_t I2cDevice::writeRegs(uint8_t reg, const uint8_t* data, size_t len)
{
    if (len > kMaxWrite) {
        return ESP_ERR_INVALID_SIZE;
    }
    // Register address and payload must go out in one transaction
    uint8_t buf[1 + kMaxWrite];
    buf[0] = reg;
    std::memcpy(&buf[1], data, len);
    return i2c_master_transmit(dev_, buf, len + 1, kTimeoutMs);
}

esp_err_t I2cDevice::readRegs(uint8_t reg, uint8_t* buf, size_t len)
{
    return i2c_master_transmit_receive(dev_, &reg, 1, buf, len, kTimeoutMs);
}