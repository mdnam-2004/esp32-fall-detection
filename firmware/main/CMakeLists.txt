if(CONFIG_FALL_APP_DATA_COLLECT)
    set(app_srcs "data_collect_main.c" "imu_bus.c" "wifi_sta.c")
else()
    set(app_srcs "fall_main.c" "imu_bus.c" "wifi_sta.c" "web_server.c")
endif()

idf_component_register(SRCS ${app_srcs}
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES mpu_6050 inmp441 fall_model
                                     esp_driver_i2c esp_driver_gpio esp_timer esp_psram
                                     esp_wifi esp_event esp_netif nvs_flash lwip
                                     esp_http_server spiffs log)

if(NOT CONFIG_FALL_APP_DATA_COLLECT)
    # Build a SPIFFS image from main/web/ and flash it into the 'spiffs' partition
    spiffs_create_partition_image(spiffs web FLASH_IN_PROJECT)
endif()
