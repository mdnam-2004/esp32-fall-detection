#pragma once

/* Wi-Fi station with automatic reconnection (exponential back-off, 1 s .. 30 s). */

#include <stdbool.h>
#include <stdint.h>

#include "esp_err.h"

/* Initialise NVS, netif and Wi-Fi and start connecting to the configured network.
 * Returns ESP_ERR_INVALID_STATE when no SSID is configured. */
esp_err_t wifi_sta_start(void);

/* Block until an IP address is obtained or the timeout expires. */
bool wifi_sta_wait_connected(uint32_t timeout_ms);

bool wifi_sta_is_connected(void);
