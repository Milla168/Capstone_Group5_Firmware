#pragma once
#include <cstddef>
#include <cstdint>
#include "driver/i2c_master.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

// Thin wrapper over the ESP-IDF 5.x I2C master driver.
// The driver already serialises single transfers. The bus mutex is for
// multi-transfer sequences (e.g. fuel gauge: write a control command, then
// read the result) that another task must not interleave with.
// The mutex is recursive: every I2cDevice call takes it, and a caller can also
// hold it around a whole sequence with I2cBus::Lock.
class I2cBus {
public:
    esp_err_t init(gpio_num_t sda, gpio_num_t scl, uint32_t hz);
    esp_err_t addDevice(uint8_t addr, i2c_master_dev_handle_t* out);

    bool probe(uint8_t addr);   // true if a device ACKs at addr
    int  scan();                // logs every address that ACKs, returns the count

    void lock()   { xSemaphoreTakeRecursive(mutex_, portMAX_DELAY); }
    void unlock() { xSemaphoreGiveRecursive(mutex_); }

    // RAII guard: I2cBus::Lock lk(bus);
    class Lock {
    public:
        explicit Lock(I2cBus& bus) : bus_(bus) { bus_.lock(); }
        ~Lock() { bus_.unlock(); }
        Lock(const Lock&) = delete;
        Lock& operator=(const Lock&) = delete;
    private:
        I2cBus& bus_;
    };

private:
    static constexpr int kProbeTimeoutMs = 20;
    i2c_master_bus_handle_t bus_ = nullptr;
    SemaphoreHandle_t mutex_ = nullptr;
    uint32_t hz_ = 0;
};

class I2cDevice {
public:
    esp_err_t attach(I2cBus& bus, uint8_t addr);
    esp_err_t writeReg(uint8_t reg, uint8_t value);
    esp_err_t write(const uint8_t* data, size_t len);   // raw transfer, first byte = register
    esp_err_t writeRegs(uint8_t reg, const uint8_t* data, size_t len);
    esp_err_t readRegs(uint8_t reg, uint8_t* buf, size_t len);

private:
    static constexpr int kTimeoutMs = 50;
    I2cBus* bus_ = nullptr;
    static constexpr size_t kMaxWrite = 32;
    i2c_master_dev_handle_t dev_ = nullptr;
};