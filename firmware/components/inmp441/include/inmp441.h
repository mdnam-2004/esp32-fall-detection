#pragma once

/*
 * INMP441 I2S MEMS microphone driver (ESP-IDF standard-mode I2S RX channel).
 *
 * The INMP441 outputs 24-bit two's complement samples left-aligned in a 32-bit slot.
 * With L/R tied to GND the microphone drives the left slot only.
 */

#include <stddef.h>
#include <stdint.h>

#include "driver/i2s_std.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int        port;             /* I2S controller number (I2S_NUM_x) */
    int        pin_bck;
    int        pin_ws;
    int        pin_data;
    uint32_t   sample_rate;
    uint32_t   dma_desc_num;     /* number of DMA descriptors */
    uint32_t   dma_frame_num;    /* frames per DMA descriptor */
} inmp441_config_t;

typedef struct {
    i2s_chan_handle_t rx;
} inmp441_t;

/* Create and enable the RX channel. */
esp_err_t inmp441_init(inmp441_t *mic, const inmp441_config_t *cfg);

/* Disable and delete the RX channel. Safe to call on an uninitialised handle. */
esp_err_t inmp441_deinit(inmp441_t *mic);

/* Read left-slot samples as signed 24-bit values (sign-extended into int32_t).
 * out_samples receives the number of samples written to samples. */
esp_err_t inmp441_read(inmp441_t *mic, int32_t *samples, size_t max_samples,
                       size_t *out_samples, TickType_t ticks_to_wait);

/* Convert one raw 32-bit slot to a signed 24-bit sample. */
static inline int32_t inmp441_convert_sample(int32_t raw_slot)
{
    return raw_slot >> 8;
}

#ifdef __cplusplus
}
#endif
