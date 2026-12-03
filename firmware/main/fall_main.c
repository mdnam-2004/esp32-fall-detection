/*
 * Wearable fall detector: MPU-6050 at 200 Hz -> 2 s sliding window (1 s stride)
 * -> INT8 1D-CNN on the ESP32-S3 -> LEDs, WebSocket dashboard and a 5 s audio clip
 * from an INMP441 microphone recorded around the fall.
 *
 * Tasks
 *   sampler    (core 1, prio 7)  IMU sampling into a ring buffer, sensor fault handling
 *   inference  (core 0, prio 5)  window extraction, classification, voting, alerts
 *   audio_rec  (core 1, prio 4)  continuous 5 s microphone ring buffer
 *   led        (core 1, prio 2)  one LED per class, all LEDs blink on sensor fault
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/gpio.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "imu_bus.h"
#include "inmp441.h"
#include "model_inference.h"
#include "mpu_6050.h"
#include "sdkconfig.h"
#include "web_server.h"
#include "wifi_sta.h"

static const char *TAG = "FALL";

/* ---- classifier ---- */
#define SAMPLE_PERIOD_MS    (1000 / IMU_SAMPLE_HZ)
#define WIN_SAMPLES         MODEL_WIN_SAMPLES          /* 2 s */
#define STRIDE_SAMPLES      (IMU_SAMPLE_HZ)            /* 1 s */
#define N_FEAT              MODEL_N_FEATURES
#define FALL_THRESHOLD      (CONFIG_FALL_THRESHOLD_PCT / 100.0f)
#define VOTE_WINDOW         5

/* ---- IMU fault handling ---- */
#define IMU_FAIL_LIMIT      20      /* consecutive bad reads (100 ms) -> sensor fault */
#define IMU_RECOVER_MS      1000    /* re-initialisation attempt period while faulted */
#define STATUS_PERIOD_MS    1000    /* dashboard refresh while no inference runs */

/* ---- LEDs: one per class ---- */
#define LED_WALKING         GPIO_NUM_4
#define LED_STANDING        GPIO_NUM_5
#define LED_ACTIVITY        GPIO_NUM_6
#define LED_FALL            GPIO_NUM_7
#define LED_FAULT           (-1)    /* queue value: blink all LEDs */
#define LED_FAULT_BLINK_MS  250

/* ---- microphone ---- */
#define MIC_I2S_PORT        I2S_NUM_1
#define MIC_PIN_BCK         GPIO_NUM_16
#define MIC_PIN_WS          GPIO_NUM_17
#define MIC_PIN_DATA        GPIO_NUM_15
#define MIC_SAMPLE_RATE     16000
#define MIC_RECORD_SECS     5
#define MIC_RING_SAMPLES    (MIC_SAMPLE_RATE * MIC_RECORD_SECS)
#define MIC_READ_CHUNK      256
#define MIC_GAIN            14      /* digital gain applied to the 16-bit sample */
#define MIC_FAIL_MS         2000    /* no data for this long -> microphone fault */
#define AUDIO_COOLDOWN_US   (10LL * 1000 * 1000)   /* at most one clip per 10 s */

static const gpio_num_t k_led_pins[MODEL_N_CLASSES] = {
    LED_WALKING, LED_STANDING, LED_ACTIVITY, LED_FALL,
};

/* IMU ring buffer, protected by s_buf_mutex */
static float s_samples[WIN_SAMPLES][N_FEAT];
static uint32_t s_wr_idx;
static uint32_t s_valid_samples;        /* contiguous good samples since the last fault */
static uint32_t s_since_infer;
static SemaphoreHandle_t s_buf_mutex;
static SemaphoreHandle_t s_infer_sem;
static volatile bool s_imu_ok = true;

/* audio ring buffer in PSRAM, protected by s_audio_mutex */
static int16_t *s_audio_ring;
static uint32_t s_audio_wr;             /* always < MIC_RING_SAMPLES */
static SemaphoreHandle_t s_audio_mutex;
static volatile bool s_audio_snap;
static volatile bool s_mic_ok;
static inmp441_t s_mic;

static QueueHandle_t s_led_queue;

/* ------------------------------------------------------------------ LEDs */
static void led_init(void)
{
    gpio_config_t io = {
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    for (int i = 0; i < MODEL_N_CLASSES; i++) {
        io.pin_bit_mask |= 1ULL << k_led_pins[i];
    }
    ESP_ERROR_CHECK(gpio_config(&io));
}

static void led_all(int level)
{
    for (int i = 0; i < MODEL_N_CLASSES; i++) {
        gpio_set_level(k_led_pins[i], level);
    }
}

static void led_task(void *arg)
{
    int state = LED_FAULT - 1;   /* nothing shown yet */
    int blink = 0;
    for (;;) {
        int next;
        const TickType_t wait = (state == LED_FAULT) ? pdMS_TO_TICKS(LED_FAULT_BLINK_MS) : portMAX_DELAY;
        if (xQueueReceive(s_led_queue, &next, wait) == pdTRUE && next != state) {
            state = next;
            led_all(0);
            if (state >= 0 && state < MODEL_N_CLASSES) {
                gpio_set_level(k_led_pins[state], 1);
            }
        }
        if (state == LED_FAULT) {
            blink ^= 1;
            led_all(blink);
        }
    }
}

static void led_show(int value)
{
    xQueueOverwrite(s_led_queue, &value);
}

/* ------------------------------------------------------------------ audio */
static void wav_write_header(uint8_t *h, uint32_t data_bytes)
{
    const uint32_t riff_size = 36 + data_bytes;
    const uint32_t fmt_size = 16, sample_rate = MIC_SAMPLE_RATE, byte_rate = MIC_SAMPLE_RATE * 2;
    const uint16_t pcm = 1, channels = 1, block_align = 2, bits = 16;

    memcpy(h + 0, "RIFF", 4);
    memcpy(h + 4, &riff_size, 4);
    memcpy(h + 8, "WAVEfmt ", 8);
    memcpy(h + 16, &fmt_size, 4);
    memcpy(h + 20, &pcm, 2);
    memcpy(h + 22, &channels, 2);
    memcpy(h + 24, &sample_rate, 4);
    memcpy(h + 28, &byte_rate, 4);
    memcpy(h + 32, &block_align, 2);
    memcpy(h + 34, &bits, 2);
    memcpy(h + 36, "data", 4);
    memcpy(h + 40, &data_bytes, 4);
}

static void audio_snapshot(void)
{
    const uint32_t data_bytes = MIC_RING_SAMPLES * sizeof(int16_t);
    uint8_t *wav = heap_caps_malloc(44 + data_bytes, MALLOC_CAP_SPIRAM);
    if (wav == NULL) {
        ESP_LOGE(TAG, "no PSRAM for the audio clip");
        return;
    }
    wav_write_header(wav, data_bytes);

    /* oldest sample first: [wr .. end) then [0 .. wr) */
    xSemaphoreTake(s_audio_mutex, portMAX_DELAY);
    const uint32_t wr = s_audio_wr;
    const size_t tail = MIC_RING_SAMPLES - wr;
    memcpy(wav + 44, &s_audio_ring[wr], tail * sizeof(int16_t));
    memcpy(wav + 44 + tail * sizeof(int16_t), &s_audio_ring[0], wr * sizeof(int16_t));
    xSemaphoreGive(s_audio_mutex);

    web_server_set_audio(wav, 44 + data_bytes);
}

static void audio_task(void *arg)
{
    static int32_t chunk[MIC_READ_CHUNK];
    int64_t last_data_us = esp_timer_get_time();

    for (;;) {
        if (s_audio_snap) {
            s_audio_snap = false;
            audio_snapshot();
        }

        size_t n = 0;
        esp_err_t err = inmp441_read(&s_mic, chunk, MIC_READ_CHUNK, &n, pdMS_TO_TICKS(100));
        const int64_t now = esp_timer_get_time();
        if (err != ESP_OK || n == 0) {
            if (s_mic_ok && now - last_data_us > MIC_FAIL_MS * 1000LL) {
                s_mic_ok = false;
                ESP_LOGE(TAG, "microphone: no data for %d ms (%s)", MIC_FAIL_MS, esp_err_to_name(err));
            }
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        last_data_us = now;
        if (!s_mic_ok) {
            s_mic_ok = true;
            ESP_LOGI(TAG, "microphone data restored");
        }

        xSemaphoreTake(s_audio_mutex, portMAX_DELAY);
        for (size_t i = 0; i < n; i++) {
            int32_t s = (chunk[i] >> 8) * MIC_GAIN;     /* 24-bit -> 16-bit with gain */
            if (s > INT16_MAX) {
                s = INT16_MAX;
            } else if (s < INT16_MIN) {
                s = INT16_MIN;
            }
            s_audio_ring[s_audio_wr] = (int16_t)s;
            s_audio_wr = (s_audio_wr + 1) % MIC_RING_SAMPLES;
        }
        xSemaphoreGive(s_audio_mutex);
    }
}

/* ------------------------------------------------------------------ IMU */
static void imu_set_fault(bool fault)
{
    if (fault == !s_imu_ok) {
        return;
    }
    s_imu_ok = !fault;
    if (fault) {
        ESP_LOGE(TAG, "IMU fault: %d consecutive bad reads, classification paused", IMU_FAIL_LIMIT);
        led_show(LED_FAULT);
    } else {
        ESP_LOGI(TAG, "IMU recovered, waiting for a fresh %d-sample window", WIN_SAMPLES);
    }
}

static void sampler_task(void *arg)
{
    TickType_t last = xTaskGetTickCount();
    uint32_t bad_reads = 0;
    int64_t last_recover_us = 0;

    for (;;) {
        mpu6050_scaled_data_t d;
        if (mpu6050_read_scaled(&d) == ESP_OK) {
            bad_reads = 0;
            imu_set_fault(false);

            xSemaphoreTake(s_buf_mutex, portMAX_DELAY);
            float *row = s_samples[s_wr_idx];
            row[0] = d.ax_g;
            row[1] = d.ay_g;
            row[2] = d.az_g;
            row[3] = d.gx_dps;
            row[4] = d.gy_dps;
            row[5] = d.gz_dps;
            s_wr_idx = (s_wr_idx + 1) % WIN_SAMPLES;
            if (s_valid_samples < WIN_SAMPLES) {
                s_valid_samples++;
            }
            if (++s_since_infer >= STRIDE_SAMPLES && s_valid_samples >= WIN_SAMPLES) {
                s_since_infer = 0;
                xSemaphoreGive(s_infer_sem);
            }
            xSemaphoreGive(s_buf_mutex);
        } else if (++bad_reads >= IMU_FAIL_LIMIT) {
            imu_set_fault(true);
            xSemaphoreTake(s_buf_mutex, portMAX_DELAY);
            s_valid_samples = 0;          /* never classify a window that spans a gap */
            s_since_infer = 0;
            xSemaphoreGive(s_buf_mutex);

            const int64_t now = esp_timer_get_time();
            if (now - last_recover_us >= IMU_RECOVER_MS * 1000LL) {
                last_recover_us = now;
                esp_err_t err = imu_bus_recover();
                ESP_LOGW(TAG, "IMU re-init: %s", esp_err_to_name(err));
            }
        }
        vTaskDelayUntil(&last, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));
    }
}

/* ------------------------------------------------------------------ inference */
static int majority_vote(const int *history, int count)
{
    int votes[MODEL_N_CLASSES] = {0};
    for (int i = 0; i < count; i++) {
        votes[history[i]]++;
    }
    int best = 0;
    for (int i = 1; i < MODEL_N_CLASSES; i++) {
        if (votes[i] > votes[best]) {
            best = i;
        }
    }
    return best;
}

static void log_result(uint32_t count, const inference_result_t *res, int vote)
{
    char line[96];
    int pos = 0;
    for (int i = 0; i < MODEL_N_CLASSES && pos < (int)sizeof(line); i++) {
        pos += snprintf(line + pos, sizeof(line) - pos, "%s %4.1f%%  ", model_get_class_name(i),
                        fminf(fmaxf(res->probs[i], 0.0f), 1.0f) * 100.0f);
    }
    ESP_LOGI(TAG, "#%lu %.1f ms | %s| -> %s, vote %s", (unsigned long)count, res->inference_time_ms,
             line, model_get_class_name(res->class_idx), model_get_class_name(vote));
}

static void inference_task(void *arg)
{
    float (*window)[N_FEAT] = heap_caps_malloc(sizeof(float[WIN_SAMPLES][N_FEAT]), MALLOC_CAP_SPIRAM);
    if (window == NULL) {
        ESP_LOGE(TAG, "no PSRAM for the inference window");
        vTaskDelete(NULL);
        return;
    }

    int history[VOTE_WINDOW];
    int hist_count = 0, hist_idx = 0;
    uint32_t count = 0;
    bool fall_active = false;
    int64_t last_clip_us = -AUDIO_COOLDOWN_US;
    web_inference_data_t status = {.instant_idx = -1, .vote_idx = -1};

    for (;;) {
        if (xSemaphoreTake(s_infer_sem, pdMS_TO_TICKS(STATUS_PERIOD_MS)) != pdTRUE) {
            /* no window (IMU fault or start-up): keep the dashboard health fields fresh */
            status.imu_ok = s_imu_ok;
            status.mic_ok = s_mic_ok;
            status.fall_alert = false;
            web_server_broadcast(&status);
            continue;
        }

        xSemaphoreTake(s_buf_mutex, portMAX_DELAY);
        const uint32_t start = s_wr_idx;          /* oldest sample */
        for (int i = 0; i < WIN_SAMPLES; i++) {
            memcpy(window[i], s_samples[(start + i) % WIN_SAMPLES], sizeof(window[0]));
        }
        xSemaphoreGive(s_buf_mutex);

        inference_result_t res;
        if (model_run_inference((const float (*)[N_FEAT])window, &res) != 0) {
            ESP_LOGE(TAG, "inference failed");
            continue;
        }
        count++;

        history[hist_idx] = res.class_idx;
        hist_idx = (hist_idx + 1) % VOTE_WINDOW;
        if (hist_count < VOTE_WINDOW) {
            hist_count++;
        }
        const int vote = majority_vote(history, hist_count);
        const float prob = res.probs[res.class_idx];
        const bool fall = (res.class_idx == MODEL_CLASS_FALL && prob >= FALL_THRESHOLD);
        log_result(count, &res, vote);

        if (fall && !fall_active) {
            ESP_LOGW(TAG, "FALL DETECTED (%.1f%%)", prob * 100.0f);
            const int64_t now = esp_timer_get_time();
            if (s_audio_ring != NULL && now - last_clip_us >= AUDIO_COOLDOWN_US) {
                last_clip_us = now;
                s_audio_snap = true;
            }
        }
        fall_active = fall;

        if (s_imu_ok) {
            led_show(res.class_idx);
        }

        status = (web_inference_data_t){
            .inference_count = count,
            .instant_idx = res.class_idx,
            .instant_prob = prob,
            .vote_idx = vote,
            .infer_ms = res.inference_time_ms,
            .fall_alert = fall,
            .imu_ok = s_imu_ok,
            .mic_ok = s_mic_ok,
        };
        memcpy(status.probs, res.probs, sizeof(status.probs));
        web_server_broadcast(&status);
    }
}

/* ------------------------------------------------------------------ start-up */
static bool mic_start(void)
{
    s_audio_ring = heap_caps_calloc(MIC_RING_SAMPLES, sizeof(int16_t), MALLOC_CAP_SPIRAM);
    s_audio_mutex = xSemaphoreCreateMutex();
    if (s_audio_ring == NULL || s_audio_mutex == NULL) {
        ESP_LOGE(TAG, "no memory for the audio ring buffer");
        free(s_audio_ring);
        s_audio_ring = NULL;
        return false;
    }
    const inmp441_config_t cfg = {
        .port = MIC_I2S_PORT,
        .pin_bck = MIC_PIN_BCK,
        .pin_ws = MIC_PIN_WS,
        .pin_data = MIC_PIN_DATA,
        .sample_rate = MIC_SAMPLE_RATE,
        .dma_desc_num = 4,
        .dma_frame_num = 512,
    };
    if (inmp441_init(&s_mic, &cfg) != ESP_OK) {
        free(s_audio_ring);
        s_audio_ring = NULL;
        return false;
    }
    return true;
}

void app_main(void)
{
    ESP_LOGI(TAG, "fall detector: 1D-CNN INT8, %d Hz, window %d, stride %d, threshold %d%%",
             IMU_SAMPLE_HZ, WIN_SAMPLES, STRIDE_SAMPLES, CONFIG_FALL_THRESHOLD_PCT);

    led_init();
    s_led_queue = xQueueCreate(1, sizeof(int));
    s_buf_mutex = xSemaphoreCreateMutex();
    s_infer_sem = xSemaphoreCreateBinary();
    configASSERT(s_led_queue && s_buf_mutex && s_infer_sem);

    for (int i = 0; i < 3; i++) {               /* lamp test */
        led_all(1);
        vTaskDelay(pdMS_TO_TICKS(150));
        led_all(0);
        vTaskDelay(pdMS_TO_TICKS(150));
    }

    if (model_init() != 0) {
        ESP_LOGE(TAG, "model initialisation failed, halting");
        led_show(LED_FAULT);
        xTaskCreatePinnedToCore(led_task, "led", 2048, NULL, 2, NULL, 1);
        return;
    }

    if (wifi_sta_start() == ESP_OK) {
        if (web_server_init() != ESP_OK) {
            ESP_LOGW(TAG, "dashboard unavailable, detection continues");
        }
    } else {
        ESP_LOGW(TAG, "running without Wi-Fi: LEDs and serial log only");
    }

    if (imu_bus_init() != ESP_OK) {
        ESP_LOGE(TAG, "MPU-6050 not found at start-up, retrying in the sampler task");
        s_imu_ok = false;
        led_show(LED_FAULT);
    }

    s_mic_ok = mic_start();
    if (!s_mic_ok) {
        ESP_LOGW(TAG, "INMP441 unavailable, fall alerts without audio clips");
    }

    xTaskCreatePinnedToCore(led_task, "led", 2048, NULL, 2, NULL, 1);
    xTaskCreatePinnedToCore(sampler_task, "sampler", 4096, NULL, 7, NULL, 1);
    xTaskCreatePinnedToCore(inference_task, "inference", 8192, NULL, 5, NULL, 0);
    if (s_mic_ok) {
        xTaskCreatePinnedToCore(audio_task, "audio_rec", 4096, NULL, 4, NULL, 1);
    }
}
