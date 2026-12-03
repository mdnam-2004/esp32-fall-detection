idf_component_register(
    SRCS "src/model_inference.cc"
    INCLUDE_DIRS "include"
    PRIV_REQUIRES esp_timer heap log
    EMBED_FILES "model/model_int8.tflite"
)
