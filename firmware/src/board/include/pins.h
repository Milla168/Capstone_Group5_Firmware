/* pin numbers in sheet - 
https://docs.google.com/spreadsheets/d/1BwV06mBhRYqv6jf6ts73wzZFlKgY_I1sVNJEafNrJG4/edit?usp=sharing */
#pragma once
#include "driver/gpio.h"
#include <cstdint>

// ---- Buttons ----
constexpr gpio_num_t PIN_BT_BUTTON       = GPIO_NUM_4;
constexpr gpio_num_t PIN_PWR_BUTTON      = GPIO_NUM_26;

// ---- LEDs ----
constexpr gpio_num_t PIN_PWR_STATUS_LED  = GPIO_NUM_19;
constexpr gpio_num_t PIN_BT_STATUS_LED   = GPIO_NUM_23;

// ---- IMU ----
constexpr gpio_num_t PIN_IMU_INT1        = GPIO_NUM_18;

// ---- Power ----
constexpr gpio_num_t PIN_FG_LOW_VOLTAGE  = GPIO_NUM_13;
constexpr gpio_num_t PIN_PGOOD           = GPIO_NUM_34;   // input-only pin

// ---- I2C bus ----
constexpr gpio_num_t PIN_I2C_SDA         = GPIO_NUM_21;
constexpr gpio_num_t PIN_I2C_SCL         = GPIO_NUM_22;
constexpr uint32_t   I2C_FREQ_HZ         = 100000;

// 7-bit device addresses on the bus
constexpr uint8_t    I2C_ADDR_IMU        = 0x6A;   // LSM6DSOX (SA0 low)
constexpr uint8_t    I2C_ADDR_FUEL_GAUGE = 0x55;