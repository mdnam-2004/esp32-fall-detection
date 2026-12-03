#include "mpu_6050.h"

#include <string.h>

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define MPU6050_WHO_AM_I_VALUE  0x68
#define I2C_TIMEOUT_MS          20

static const char *TAG = "MPU6050";
static mpu6050_config_t s_cfg;

static float accel_sensitivity(mpu6050_accel_fs_t fs)
{
    switch (fs) {
    case MPU6050_ACCEL_FS_4G:  return 8192.0f;
    case MPU6050_ACCEL_FS_8G:  return 4096.0f;
    case MPU6050_ACCEL_FS_16G: return 2048.0f;
    default:                   return 16384.0f;
    }
}

static float gyro_sensitivity(mpu6050_gyro_fs_t fs)
{
    switch (fs) {
    case MPU6050_GYRO_FS_500DPS:  return 65.5f;
    case MPU6050_GYRO_FS_1000DPS: return 32.8f;
    case MPU6050_GYRO_FS_2000DPS: return 16.4f;
    default:                      return 131.0f;
    }
}

static esp_err_t write_reg(uint8_t reg, uint8_t data)
{
    uint8_t buf[2] = {reg, data};
    return i2c_master_transmit(s_cfg.i2c_dev, buf, sizeof(buf), I2C_TIMEOUT_MS);
}

static esp_err_t read_regs(uint8_t reg, uint8_t *data, size_t len)
{
    return i2c_master_transmit_receive(s_cfg.i2c_dev, &reg, 1, data, len, I2C_TIMEOUT_MS);
}

esp_err_t mpu6050_init(const mpu6050_config_t *config)
{
    if (config == NULL || config->i2c_dev == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    memcpy(&s_cfg, config, sizeof(s_cfg));

    esp_err_t ret = write_reg(MPU6050_REG_PWR_MGMT_1, 0x80);   /* device reset */
    if (ret != ESP_OK) {
        return ret;
    }
    vTaskDelay(pdMS_TO_TICKS(100));

    uint8_t who = 0;
    ret = read_regs(MPU6050_REG_WHO_AM_I, &who, 1);
    if (ret != ESP_OK) {
        return ret;
    }
    if (who == 0x00 || who == 0xFF) {
        ESP_LOGE(TAG, "no device answers WHO_AM_I (0x%02X)", who);
        return ESP_ERR_NOT_FOUND;
    }
    if (who != MPU6050_WHO_AM_I_VALUE) {
        /* Many GY-521 clones report 0x70/0x72/0x98 but are register compatible */
        ESP_LOGW(TAG, "WHO_AM_I 0x%02X (expected 0x%02X), continuing as compatible",
                 who, MPU6050_WHO_AM_I_VALUE);
    }

    uint16_t sr = s_cfg.sample_rate_hz;
    if (sr < 4) {
        sr = 4;
    } else if (sr > 1000) {
        sr = 1000;
    }

    const uint8_t init_seq[][2] = {
        {MPU6050_REG_PWR_MGMT_1, 0x01},                        /* wake, PLL on gyro X */
        {MPU6050_REG_PWR_MGMT_2, 0x00},                        /* all axes enabled */
        {MPU6050_REG_CONFIG, (uint8_t)s_cfg.dlpf},
        {MPU6050_REG_SMPLRT_DIV, (uint8_t)(1000 / sr - 1)},
        {MPU6050_REG_GYRO_CONFIG, (uint8_t)(s_cfg.gyro_fs << 3)},
        {MPU6050_REG_ACCEL_CONFIG, (uint8_t)(s_cfg.accel_fs << 3)},
    };
    for (size_t i = 0; i < sizeof(init_seq) / sizeof(init_seq[0]); i++) {
        ret = write_reg(init_seq[i][0], init_seq[i][1]);
        if (ret != ESP_OK) {
            return ret;
        }
    }
    return ESP_OK;
}

esp_err_t mpu6050_read_raw(mpu6050_raw_data_t *raw)
{
    if (raw == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    uint8_t buf[14];
    esp_err_t ret = read_regs(MPU6050_REG_ACCEL_XOUT_H, buf, sizeof(buf));
    if (ret != ESP_OK) {
        return ret;
    }
    raw->ax   = (int16_t)((buf[0] << 8) | buf[1]);
    raw->ay   = (int16_t)((buf[2] << 8) | buf[3]);
    raw->az   = (int16_t)((buf[4] << 8) | buf[5]);
    raw->temp = (int16_t)((buf[6] << 8) | buf[7]);
    raw->gx   = (int16_t)((buf[8] << 8) | buf[9]);
    raw->gy   = (int16_t)((buf[10] << 8) | buf[11]);
    raw->gz   = (int16_t)((buf[12] << 8) | buf[13]);
    return ESP_OK;
}

bool mpu6050_frame_is_invalid(const mpu6050_raw_data_t *raw)
{
    const int16_t v[6] = {raw->ax, raw->ay, raw->az, raw->gx, raw->gy, raw->gz};
    bool all_zero = true;
    bool all_ones = true;
    for (int i = 0; i < 6; i++) {
        all_zero &= (v[i] == 0);
        all_ones &= (v[i] == -1);
    }
    return all_zero || all_ones;
}

esp_err_t mpu6050_read_scaled(mpu6050_scaled_data_t *scaled)
{
    if (scaled == NULL) {
        return ESP_ERR_INVALID_ARG;
    }
    mpu6050_raw_data_t raw;
    esp_err_t ret = mpu6050_read_raw(&raw);
    if (ret != ESP_OK) {
        return ret;
    }
    if (mpu6050_frame_is_invalid(&raw)) {
        return ESP_ERR_INVALID_RESPONSE;
    }

    const float acc  = accel_sensitivity(s_cfg.accel_fs);
    const float gyro = gyro_sensitivity(s_cfg.gyro_fs);
    scaled->ax_g   = raw.ax / acc;
    scaled->ay_g   = raw.ay / acc;
    scaled->az_g   = raw.az / acc;
    scaled->gx_dps = raw.gx / gyro;
    scaled->gy_dps = raw.gy / gyro;
    scaled->gz_dps = raw.gz / gyro;
    scaled->temp_c = raw.temp / 340.0f + 36.53f;
    return ESP_OK;
}
