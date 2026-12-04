#pragma once
#include <cstddef>
#include <cstdint>
#include "driver/i2c_master.h"

// Thin wrapper over the ESP-IDF 5.x I2C master driver.
// The driver locks the bus internally, so the IMU (core 1 task) and the
// fuel gauge (super loop) can share it safely.
class I2cBus {
public:
    esp_err_t init(gpio_num_t sda, gpio_num_t scl, uint32_t hz = 400000);
    esp_err_t addDevice(uint8_t addr, i2c_master_dev_handle_t* out);

private:
    i2c_master_bus_handle_t bus_ = nullptr;
    uint32_t hz_ = 400000;
};

class I2cDevice {
public:
    esp_err_t attach(I2cBus& bus, uint8_t addr) { return bus.addDevice(addr, &dev_); }
    esp_err_t writeReg(uint8_t reg, uint8_t value);
    esp_err_t writeRegs(uint8_t reg, const uint8_t* data, size_t len);
    esp_err_t readRegs(uint8_t reg, uint8_t* buf, size_t len);

private:
    static constexpr int kTimeoutMs = 50;
    static constexpr size_t kMaxWrite = 32;
    i2c_master_dev_handle_t dev_ = nullptr;
};
