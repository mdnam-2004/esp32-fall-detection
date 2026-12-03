#include "imu_bus.h"

#include "driver/i2c_master.h"
#include "esp_check.h"
#include "esp_log.h"
#include "mpu_6050.h"

#define I2C_PORT     I2C_NUM_0
#define I2C_SDA_PIN  GPIO_NUM_20
#define I2C_SCL_PIN  GPIO_NUM_21
#define I2C_CLK_HZ   400000

static const char *TAG = "IMU";
static i2c_master_bus_handle_t s_bus;
static i2c_master_dev_handle_t s_dev;

static esp_err_t configure_sensor(void)
{
    const mpu6050_config_t cfg = {
        .i2c_dev        = s_dev,
        .accel_fs       = MPU6050_ACCEL_FS_16G,
        .gyro_fs        = MPU6050_GYRO_FS_2000DPS,
        .dlpf           = MPU6050_DLPF_184HZ,
        .sample_rate_hz = IMU_SAMPLE_HZ,
    };
    return mpu6050_init(&cfg);
}

esp_err_t imu_bus_init(void)
{
    const i2c_master_bus_config_t bus_cfg = {
        .i2c_port          = I2C_PORT,
        .sda_io_num        = I2C_SDA_PIN,
        .scl_io_num        = I2C_SCL_PIN,
        .clk_source        = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    ESP_RETURN_ON_ERROR(i2c_new_master_bus(&bus_cfg, &s_bus), TAG, "i2c_new_master_bus");

    const i2c_device_config_t dev_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address  = MPU6050_ADDR_LOW,
        .scl_speed_hz    = I2C_CLK_HZ,
    };
    ESP_RETURN_ON_ERROR(i2c_master_bus_add_device(s_bus, &dev_cfg, &s_dev), TAG, "add MPU-6050");
    ESP_RETURN_ON_ERROR(configure_sensor(), TAG, "MPU-6050 not responding on SDA %d / SCL %d",
                        I2C_SDA_PIN, I2C_SCL_PIN);
    ESP_LOGI(TAG, "MPU-6050 ready at %d Hz", IMU_SAMPLE_HZ);
    return ESP_OK;
}

esp_err_t imu_bus_recover(void)
{
    if (s_bus == NULL || s_dev == NULL) {
        return ESP_ERR_INVALID_STATE;
    }
    i2c_master_bus_reset(s_bus);   /* clocks out a slave stuck holding SDA low */
    return configure_sensor();
}
