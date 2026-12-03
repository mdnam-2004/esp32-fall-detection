#include "web_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_spiffs.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#define SPIFFS_BASE     "/spiffs"
#define WS_MAX_CLIENTS  4
#define WS_JSON_MAX     384
#define AUDIO_CHUNK     1024

static const char *TAG = "WEB";

static httpd_handle_t    s_server;
static SemaphoreHandle_t s_audio_mtx;
static uint8_t          *s_audio_wav;
static size_t            s_audio_len;

static esp_err_t spiffs_init(void)
{
    const esp_vfs_spiffs_conf_t cfg = {
        .base_path              = SPIFFS_BASE,
        .partition_label        = "spiffs",
        .max_files              = 6,
        .format_if_mount_failed = false,
    };
    esp_err_t ret = esp_vfs_spiffs_register(&cfg);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "SPIFFS mount failed: %s (flash the spiffs image)", esp_err_to_name(ret));
        return ret;
    }
    size_t total = 0, used = 0;
    esp_spiffs_info(cfg.partition_label, &total, &used);
    ESP_LOGI(TAG, "SPIFFS %u / %u bytes used", (unsigned)used, (unsigned)total);
    return ESP_OK;
}

static esp_err_t serve_file(httpd_req_t *req, const char *path, const char *ctype)
{
    char fp[64];
    snprintf(fp, sizeof(fp), SPIFFS_BASE "%s", path);
    FILE *f = fopen(fp, "r");
    if (f == NULL) {
        httpd_resp_send_404(req);
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, ctype);
    httpd_resp_set_hdr(req, "Cache-Control", "no-cache");

    char buf[512];
    size_t n;
    esp_err_t ret = ESP_OK;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        ret = httpd_resp_send_chunk(req, buf, n);
        if (ret != ESP_OK) {
            break;
        }
    }
    fclose(f);
    if (ret == ESP_OK) {
        ret = httpd_resp_send_chunk(req, NULL, 0);
    }
    return ret;
}

static esp_err_t h_root(httpd_req_t *r) { return serve_file(r, "/index.html", "text/html"); }
static esp_err_t h_css(httpd_req_t *r)  { return serve_file(r, "/style.css", "text/css"); }
static esp_err_t h_js(httpd_req_t *r)   { return serve_file(r, "/app.js", "application/javascript"); }

static esp_err_t h_favicon(httpd_req_t *r)
{
    httpd_resp_set_status(r, "204 No Content");
    return httpd_resp_send(r, NULL, 0);
}

static esp_err_t h_audio(httpd_req_t *req)
{
    xSemaphoreTake(s_audio_mtx, portMAX_DELAY);
    if (s_audio_wav == NULL) {
        xSemaphoreGive(s_audio_mtx);
        httpd_resp_send_404(req);
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "audio/wav");
    httpd_resp_set_hdr(req, "Cache-Control", "no-cache");

    esp_err_t ret = ESP_OK;
    for (size_t sent = 0; sent < s_audio_len && ret == ESP_OK; sent += AUDIO_CHUNK) {
        size_t n = s_audio_len - sent;
        if (n > AUDIO_CHUNK) {
            n = AUDIO_CHUNK;
        }
        ret = httpd_resp_send_chunk(req, (const char *)s_audio_wav + sent, n);
    }
    if (ret == ESP_OK) {
        ret = httpd_resp_send_chunk(req, NULL, 0);
    }
    xSemaphoreGive(s_audio_mtx);
    return ret;
}

static esp_err_t h_ws(httpd_req_t *req)
{
    if (req->method == HTTP_GET) {
        ESP_LOGI(TAG, "WebSocket client fd %d", httpd_req_to_sockfd(req));
        return ESP_OK;
    }
    /* Clients only listen; drain and ignore incoming frames */
    uint8_t buf[64];
    httpd_ws_frame_t frm = {.payload = buf};
    return httpd_ws_recv_frame(req, &frm, sizeof(buf));
}

typedef struct {
    size_t len;
    char json[WS_JSON_MAX];
} ws_msg_t;

static void ws_broadcast_cb(void *arg)
{
    ws_msg_t *msg = (ws_msg_t *)arg;
    size_t n = WS_MAX_CLIENTS;
    int fds[WS_MAX_CLIENTS];

    if (s_server != NULL && httpd_get_client_list(s_server, &n, fds) == ESP_OK) {
        httpd_ws_frame_t frm = {
            .type    = HTTPD_WS_TYPE_TEXT,
            .payload = (uint8_t *)msg->json,
            .len     = msg->len,
        };
        for (size_t i = 0; i < n; i++) {
            if (httpd_ws_get_fd_info(s_server, fds[i]) == HTTPD_WS_CLIENT_WEBSOCKET) {
                httpd_ws_send_frame_async(s_server, fds[i], &frm);
            }
        }
    }
    free(msg);
}

void web_server_broadcast(const web_inference_data_t *d)
{
    if (s_server == NULL || d == NULL) {
        return;
    }
    ws_msg_t *msg = malloc(sizeof(*msg));
    if (msg == NULL) {
        return;
    }

    xSemaphoreTake(s_audio_mtx, portMAX_DELAY);
    const bool has_audio = (s_audio_wav != NULL);
    xSemaphoreGive(s_audio_mtx);

    int len = snprintf(msg->json, sizeof(msg->json),
        "{\"count\":%lu,\"i_idx\":%d,\"i_name\":\"%s\",\"i_prob\":%.1f,"
        "\"v_idx\":%d,\"v_name\":\"%s\",\"fall\":%s,\"has_audio\":%s,"
        "\"imu_ok\":%s,\"mic_ok\":%s,"
        "\"p0\":%.1f,\"p1\":%.1f,\"p2\":%.1f,\"p3\":%.1f,\"ms\":%.1f}",
        (unsigned long)d->inference_count, d->instant_idx, model_get_class_name(d->instant_idx),
        d->instant_prob * 100.0f, d->vote_idx, model_get_class_name(d->vote_idx),
        d->fall_alert ? "true" : "false", has_audio ? "true" : "false",
        d->imu_ok ? "true" : "false", d->mic_ok ? "true" : "false",
        d->probs[0] * 100.0f, d->probs[1] * 100.0f, d->probs[2] * 100.0f, d->probs[3] * 100.0f,
        d->infer_ms);
    if (len <= 0 || len >= (int)sizeof(msg->json)) {
        free(msg);
        return;
    }
    msg->len = (size_t)len;
    if (httpd_queue_work(s_server, ws_broadcast_cb, msg) != ESP_OK) {
        free(msg);
    }
}

void web_server_set_audio(uint8_t *wav_data, size_t wav_len)
{
    if (s_audio_mtx == NULL) {
        free(wav_data);
        return;
    }
    xSemaphoreTake(s_audio_mtx, portMAX_DELAY);
    free(s_audio_wav);
    s_audio_wav = wav_data;
    s_audio_len = wav_len;
    xSemaphoreGive(s_audio_mtx);
    ESP_LOGI(TAG, "audio clip stored: %u bytes", (unsigned)wav_len);
}

esp_err_t web_server_init(void)
{
    s_audio_mtx = xSemaphoreCreateMutex();
    if (s_audio_mtx == NULL) {
        return ESP_ERR_NO_MEM;
    }
    esp_err_t ret = spiffs_init();
    if (ret != ESP_OK) {
        return ret;
    }

    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.max_uri_handlers = 8;
    cfg.stack_size = 8192;
    cfg.lru_purge_enable = true;
    ret = httpd_start(&s_server, &cfg);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "httpd_start failed: %s", esp_err_to_name(ret));
        return ret;
    }

    static const httpd_uri_t uris[] = {
        {.uri = "/",            .method = HTTP_GET, .handler = h_root},
        {.uri = "/style.css",   .method = HTTP_GET, .handler = h_css},
        {.uri = "/app.js",      .method = HTTP_GET, .handler = h_js},
        {.uri = "/favicon.ico", .method = HTTP_GET, .handler = h_favicon},
        {.uri = "/audio",       .method = HTTP_GET, .handler = h_audio},
        {.uri = "/ws",          .method = HTTP_GET, .handler = h_ws, .is_websocket = true},
    };
    for (size_t i = 0; i < sizeof(uris) / sizeof(uris[0]); i++) {
        httpd_register_uri_handler(s_server, &uris[i]);
    }
    ESP_LOGI(TAG, "HTTP server on port 80");
    return ESP_OK;
}
