/*
 * Data-collection firmware: streams raw MPU-6050 samples at 200 Hz to a PC over TCP.
 * The PC side (training/collect_data.py) labels and stores the recordings as CSV.
 *
 * Line format: <seq>,<t_ms>,<ax_g>,<ay_g>,<az_g>,<gx_dps>,<gy_dps>,<gz_dps>\n
 *
 * The sampler never blocks on the network: lines go through a stream buffer to a
 * separate sender task that owns the socket. When the link is down the buffer
 * overflows and samples are dropped; seq keeps counting so the gap is visible on the PC.
 */
#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/stream_buffer.h"
#include "freertos/task.h"
#include "imu_bus.h"
#include "lwip/sockets.h"
#include "mpu_6050.h"
#include "sdkconfig.h"
#include "wifi_sta.h"

#define SAMPLE_PERIOD_MS   (1000 / IMU_SAMPLE_HZ)
#define STREAM_BYTES       (16 * 1024)    /* ~1.3 s of samples */
#define SEND_CHUNK         1024
#define IMU_FAIL_LIMIT     20
#define RECONNECT_MS       2000

static const char *TAG = "COLLECT";
static StreamBufferHandle_t s_stream;
static uint32_t s_dropped;

static int tcp_open(void)
{
    struct sockaddr_in dest = {
        .sin_family = AF_INET,
        .sin_port = htons(CONFIG_FALL_COLLECT_SERVER_PORT),
    };
    if (inet_pton(AF_INET, CONFIG_FALL_COLLECT_SERVER_IP, &dest.sin_addr) != 1) {
        ESP_LOGE(TAG, "invalid server address \"%s\"", CONFIG_FALL_COLLECT_SERVER_IP);
        return -1;
    }
    int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock < 0) {
        return -1;
    }
    const int one = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    if (connect(sock, (struct sockaddr *)&dest, sizeof(dest)) != 0) {
        ESP_LOGW(TAG, "connect %s:%d failed (errno %d)", CONFIG_FALL_COLLECT_SERVER_IP,
                 CONFIG_FALL_COLLECT_SERVER_PORT, errno);
        close(sock);
        return -1;
    }
    ESP_LOGI(TAG, "streaming to %s:%d", CONFIG_FALL_COLLECT_SERVER_IP, CONFIG_FALL_COLLECT_SERVER_PORT);
    return sock;
}

static bool send_all(int sock, const char *buf, size_t len)
{
    while (len > 0) {
        int n = send(sock, buf, len, 0);
        if (n <= 0) {
            return false;
        }
        buf += n;
        len -= (size_t)n;
    }
    return true;
}

static void sender_task(void *arg)
{
    static char chunk[SEND_CHUNK];
    int sock = -1;

    for (;;) {
        if (sock < 0) {
            if (!wifi_sta_wait_connected(RECONNECT_MS) || (sock = tcp_open()) < 0) {
                xStreamBufferReset(s_stream);           /* discard stale samples */
                vTaskDelay(pdMS_TO_TICKS(RECONNECT_MS));
                continue;
            }
        }
        size_t n = xStreamBufferReceive(s_stream, chunk, sizeof(chunk), pdMS_TO_TICKS(100));
        if (n > 0 && !send_all(sock, chunk, n)) {
            ESP_LOGW(TAG, "send failed (errno %d), reconnecting", errno);
            close(sock);
            sock = -1;
        }
    }
}

static void sampler_task(void *arg)
{
    uint32_t seq = 0, bad_reads = 0;
    const int64_t t0 = esp_timer_get_time();
    TickType_t last = xTaskGetTickCount();
    char line[96];

    for (;;) {
        vTaskDelayUntil(&last, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));
        seq++;

        mpu6050_scaled_data_t d;
        if (mpu6050_read_scaled(&d) != ESP_OK) {
            if (++bad_reads == IMU_FAIL_LIMIT) {
                ESP_LOGE(TAG, "IMU fault, re-initialising: %s", esp_err_to_name(imu_bus_recover()));
                bad_reads = 0;
            }
            continue;
        }
        bad_reads = 0;

        const long t_ms = (long)((esp_timer_get_time() - t0) / 1000);
        int n = snprintf(line, sizeof(line), "%lu,%ld,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f\n",
                         (unsigned long)seq, t_ms, d.ax_g, d.ay_g, d.az_g, d.gx_dps, d.gy_dps, d.gz_dps);
        if (n <= 0 || n >= (int)sizeof(line)) {
            continue;
        }
        if (xStreamBufferSpacesAvailable(s_stream) < (size_t)n) {
            if ((s_dropped++ % IMU_SAMPLE_HZ) == 0) {
                ESP_LOGW(TAG, "link slow or down, %lu samples dropped", (unsigned long)s_dropped);
            }
            continue;
        }
        xStreamBufferSend(s_stream, line, (size_t)n, 0);
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "IMU data collection, %d Hz -> %s:%d", IMU_SAMPLE_HZ, CONFIG_FALL_COLLECT_SERVER_IP,
             CONFIG_FALL_COLLECT_SERVER_PORT);

    if (wifi_sta_start() != ESP_OK) {
        ESP_LOGE(TAG, "Wi-Fi is required in data-collection mode");
        return;
    }
    ESP_ERROR_CHECK(imu_bus_init());

    s_stream = xStreamBufferCreate(STREAM_BYTES, 1);
    configASSERT(s_stream);
    xTaskCreatePinnedToCore(sender_task, "sender", 4096, NULL, 5, NULL, 0);
    xTaskCreatePinnedToCore(sampler_task, "sampler", 4096, NULL, 7, NULL, 1);
}
