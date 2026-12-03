idf_component_register(
    SRCS "mpu_6050.c"
    INCLUDE_DIRS "include"
    REQUIRES esp_driver_i2c
    PRIV_REQUIRES log
)
