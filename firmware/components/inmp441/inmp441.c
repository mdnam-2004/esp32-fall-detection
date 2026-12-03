#include "inmp441.h"

#include "esp_check.h"
#include "esp_log.h"

static const char *TAG = "INMP441";

esp_err_t inmp441_init(inmp441_t *mic, const inmp441_config_t *cfg)
{
    ESP_RETURN_ON_FALSE(mic && cfg, ESP_ERR_INVALID_ARG, TAG, "null argument");
    mic->rx = NULL;

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(cfg->port, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num  = cfg->dma_desc_num;
    chan_cfg.dma_frame_num = cfg->dma_frame_num;
    ESP_RETURN_ON_ERROR(i2s_new_channel(&chan_cfg, NULL, &mic->rx), TAG, "i2s_new_channel");

    i2s_std_config_t std_cfg = {
        .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(cfg->sample_rate),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = cfg->pin_bck,
            .ws   = cfg->pin_ws,
            .dout = I2S_GPIO_UNUSED,
            .din  = cfg->pin_data,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    esp_err_t err = i2s_channel_init_std_mode(mic->rx, &std_cfg);
    if (err == ESP_OK) {
        err = i2s_channel_enable(mic->rx);
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "channel setup failed: %s", esp_err_to_name(err));
        i2s_del_channel(mic->rx);
        mic->rx = NULL;
        return err;
    }

    ESP_LOGI(TAG, "ready: port %d, %lu Hz, DMA %lux%lu", (int)cfg->port,
             (unsigned long)cfg->sample_rate, (unsigned long)cfg->dma_desc_num,
             (unsigned long)cfg->dma_frame_num);
    return ESP_OK;
}

esp_err_t inmp441_deinit(inmp441_t *mic)
{
    if (mic == NULL || mic->rx == NULL) {
        return ESP_OK;
    }
    i2s_channel_disable(mic->rx);
    esp_err_t err = i2s_del_channel(mic->rx);
    mic->rx = NULL;
    return err;
}

esp_err_t inmp441_read(inmp441_t *mic, int32_t *samples, size_t max_samples,
                       size_t *out_samples, TickType_t ticks_to_wait)
{
    if (mic == NULL || mic->rx == NULL || samples == NULL || out_samples == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    size_t bytes_read = 0;
    esp_err_t err = i2s_channel_read(mic->rx, samples, max_samples * sizeof(int32_t),
                                     &bytes_read, pdTICKS_TO_MS(ticks_to_wait));
    size_t n = bytes_read / sizeof(int32_t);
    for (size_t i = 0; i < n; i++) {
        samples[i] = inmp441_convert_sample(samples[i]);
    }
    *out_samples = n;
    return err;
}
