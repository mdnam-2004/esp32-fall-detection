#pragma once

/* I2C bus and MPU-6050 bring-up shared by the inference and data-collection firmware. */

#include "esp_err.h"

#define IMU_SAMPLE_HZ 200

/* Create the I2C master bus, attach the MPU-6050 and configure it
 * (200 Hz, DLPF 184 Hz, +-16 g, +-2000 deg/s). */
esp_err_t imu_bus_init(void);

/* Re-run the sensor configuration after a fault (bus glitch, sensor brown-out).
 * The I2C bus is reset first. */
esp_err_t imu_bus_recover(void);
