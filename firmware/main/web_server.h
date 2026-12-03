#pragma once

/* HTTP dashboard (SPIFFS static files), WebSocket push of every inference and
 * download of the last pre-fall audio clip. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"
#include "model_inference.h"

typedef struct {
    uint32_t inference_count;
    int      instant_idx;
    float    instant_prob;
    int      vote_idx;
    float    probs[MODEL_N_CLASSES];
    float    infer_ms;
    bool     fall_alert;
    bool     imu_ok;
    bool     mic_ok;
} web_inference_data_t;

/* Mount SPIFFS and start the HTTP server. Requires the network stack (wifi_sta_start). */
esp_err_t web_server_init(void);

/* Push one inference result to every connected WebSocket client (non-blocking). */
void web_server_broadcast(const web_inference_data_t *data);

/* Hand over a heap-allocated WAV clip; the server takes ownership and frees the previous one. */
void web_server_set_audio(uint8_t *wav_data, size_t wav_len);
