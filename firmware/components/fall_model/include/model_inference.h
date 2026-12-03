#pragma once

/* INT8 1D-CNN activity classifier (TFLite Micro). Input: 400 x 6 IMU window at 200 Hz. */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MODEL_N_FEATURES  6     /* ax, ay, az [g], gx, gy, gz [deg/s] */
#define MODEL_WIN_SAMPLES 400   /* 2 s at 200 Hz */
#define MODEL_N_CLASSES   4

typedef enum {
    MODEL_CLASS_WALKING  = 0,
    MODEL_CLASS_STANDING = 1,
    MODEL_CLASS_ACTIVITY = 2,
    MODEL_CLASS_FALL     = 3,
} model_class_t;

typedef struct {
    int   class_idx;
    float probs[MODEL_N_CLASSES];
    float inference_time_ms;
} inference_result_t;

/* Allocate the tensor arena in PSRAM, load the embedded model and check tensor shapes.
 * Returns 0 on success. */
int model_init(void);

/* Normalise, quantise and classify one window. Returns 0 on success. */
int model_run_inference(const float window[][MODEL_N_FEATURES], inference_result_t *result);

/* Class label in English ("walking", "standing", "activity", "fall"), "unknown" if out of range. */
const char *model_get_class_name(int class_idx);

#ifdef __cplusplus
}
#endif
