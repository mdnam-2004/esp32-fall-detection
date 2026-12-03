#include "model_inference.h"
#include "norm_params.h"

#include <cmath>
#include <cstring>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#if __has_include("tensorflow/lite/micro/schema/schema_generated.h")
#include "tensorflow/lite/micro/schema/schema_generated.h"   /* esp-tflite-micro >= 1.4 */
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif

static_assert(NORM_N_FEATURES == MODEL_N_FEATURES, "normalisation size mismatch");

extern const uint8_t model_start[] asm("_binary_model_int8_tflite_start");
extern const uint8_t model_end[] asm("_binary_model_int8_tflite_end");

static const char *TAG = "MODEL";

static constexpr int kTensorArenaSize = 1024 * 1024;
static const char *const kClassNames[MODEL_N_CLASSES] = {"walking", "standing", "activity", "fall"};

static uint8_t *s_arena = nullptr;
static tflite::MicroInterpreter *s_interpreter = nullptr;
static float s_in_scale = 0.0f;
static int32_t s_in_zero = 0;
static float s_out_scale = 0.0f;
static int32_t s_out_zero = 0;

extern "C" int model_init(void)
{
    if (s_interpreter != nullptr) {
        return 0;
    }

    s_arena = static_cast<uint8_t *>(heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM));
    if (s_arena == nullptr) {
        ESP_LOGE(TAG, "cannot allocate %d byte arena in PSRAM", kTensorArenaSize);
        return -1;
    }

    const tflite::Model *model = tflite::GetModel(model_start);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "schema version %lu, expected %d", (unsigned long)model->version(),
                 TFLITE_SCHEMA_VERSION);
        return -1;
    }

    static tflite::MicroMutableOpResolver<13> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddMaxPool2D();
    resolver.AddAveragePool2D();
    resolver.AddMean();
    resolver.AddFullyConnected();
    resolver.AddReshape();
    resolver.AddSoftmax();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddPad();
    resolver.AddLogistic();
    resolver.AddExpandDims();

    static tflite::MicroInterpreter interpreter(model, resolver, s_arena, kTensorArenaSize);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed (missing operator in the resolver?)");
        return -1;
    }

    TfLiteTensor *in = interpreter.input(0);
    TfLiteTensor *out = interpreter.output(0);
    if (in->type != kTfLiteInt8 || out->type != kTfLiteInt8) {
        ESP_LOGE(TAG, "model must be fully INT8 quantised");
        return -1;
    }
    if (in->bytes != (size_t)MODEL_WIN_SAMPLES * MODEL_N_FEATURES ||
        out->bytes != (size_t)MODEL_N_CLASSES) {
        ESP_LOGE(TAG, "tensor size mismatch: input %u B, output %u B", (unsigned)in->bytes,
                 (unsigned)out->bytes);
        return -1;
    }

    s_in_scale = in->params.scale;
    s_in_zero = in->params.zero_point;
    s_out_scale = out->params.scale;
    s_out_zero = out->params.zero_point;
    s_interpreter = &interpreter;

    ESP_LOGI(TAG, "model %d B, arena used %u / %d B, in scale %.6f zp %ld, out scale %.6f zp %ld",
             (int)(model_end - model_start), (unsigned)interpreter.arena_used_bytes(),
             kTensorArenaSize, s_in_scale, (long)s_in_zero, s_out_scale, (long)s_out_zero);
    return 0;
}

extern "C" int model_run_inference(const float window[][MODEL_N_FEATURES], inference_result_t *result)
{
    if (s_interpreter == nullptr || window == nullptr || result == nullptr) {
        return -1;
    }

    const int64_t t0 = esp_timer_get_time();
    int8_t *in = s_interpreter->input(0)->data.int8;

    for (int i = 0; i < MODEL_WIN_SAMPLES; i++) {
        for (int j = 0; j < MODEL_N_FEATURES; j++) {
            const float z = (window[i][j] - NORM_MEAN[j]) / NORM_STD[j];
            int32_t q = (int32_t)lroundf(z / s_in_scale) + s_in_zero;
            if (q < -128) {
                q = -128;
            } else if (q > 127) {
                q = 127;
            }
            in[i * MODEL_N_FEATURES + j] = (int8_t)q;
        }
    }

    if (s_interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Invoke failed");
        return -1;
    }

    const int8_t *out = s_interpreter->output(0)->data.int8;
    int best = 0;
    for (int i = 0; i < MODEL_N_CLASSES; i++) {
        result->probs[i] = ((float)out[i] - (float)s_out_zero) * s_out_scale;
        if (result->probs[i] > result->probs[best]) {
            best = i;
        }
    }
    result->class_idx = best;
    result->inference_time_ms = (float)(esp_timer_get_time() - t0) / 1000.0f;
    return 0;
}

extern "C" const char *model_get_class_name(int class_idx)
{
    if (class_idx < 0 || class_idx >= MODEL_N_CLASSES) {
        return "unknown";
    }
    return kClassNames[class_idx];
}
