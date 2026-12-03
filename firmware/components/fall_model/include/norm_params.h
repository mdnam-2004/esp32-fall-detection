#pragma once

/* Per-feature z-score parameters computed on the training set (training/train.py). */

#define NORM_N_FEATURES 6

static const float NORM_MEAN[NORM_N_FEATURES] = {
    -0.13248540f, -0.07311290f, 0.88753623f, -2.58231735f, -1.64571393f, 5.52073574f
};

static const float NORM_STD[NORM_N_FEATURES] = {
    0.40178075f, 0.33228311f, 0.54213142f, 27.95167160f, 48.33598709f, 51.21439362f
};
