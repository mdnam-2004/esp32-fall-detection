"""Train the fall-detection 1D-CNN, quantise it to INT8 and export it for the ESP32-S3.

Pipeline
  1. Load dataset/<class>/*.csv and cut 2 s windows (1 s stride for falls, 2 s otherwise).
  2. Stratified 80/10/10 split (by window, or by recording with --split file).
  3. Per-feature z-score from the training set.
  4. 3-stage 1D-CNN (Conv1D x2 per stage, BatchNorm, dropout, global average pooling).
  5. Train with class weights, early stopping and LR decay.
  6. Full-integer INT8 conversion with a representative dataset; float32 vs INT8 evaluation.
  7. Export model_int8.tflite, norm_mean/std.npy and norm_params.h
     (--install copies the model and header into firmware/components/fall_model).

    python train.py [--epochs 80] [--split window|file] [--install]
"""
import argparse
import os
import random
import shutil
from collections import Counter

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from imu_common import CLASSES, DATASET_DIR, FEATURES, N_FEAT, OUTPUT_DIR, ROOT, WIN_SAMPLES, quantize

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import callbacks, layers, regularizers  # noqa: E402

FALL_STRIDE = 200     # falls are short events: 50 % overlap
OTHER_STRIDE = 400    # continuous activities: no overlap
SEED = 42
FIRMWARE_MODEL_DIR = ROOT.parent / 'firmware' / 'components' / 'fall_model'


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def windows(data, stride):
    starts = range(0, len(data) - WIN_SAMPLES + 1, stride)
    return np.stack([data[s:s + WIN_SAMPLES] for s in starts]) if len(starts) else None


def load_dataset():
    """Returns X (n, 400, 6), y (n,), group id per window (source recording)."""
    X, y, groups = [], [], []
    for label_idx, label in enumerate(CLASSES):
        files = sorted((DATASET_DIR / label).glob('*.csv'))
        stride = FALL_STRIDE if label == 'fall' else OTHER_STRIDE
        n_before = len(y)
        for f in files:
            try:
                data = pd.read_csv(f, usecols=FEATURES)[FEATURES].to_numpy(np.float32)
            except (ValueError, OSError) as e:
                print(f'  skip {f.name}: {e}')
                continue
            w = windows(data, stride)
            if w is None:
                continue
            X.append(w)
            y += [label_idx] * len(w)
            groups += [f'{label}/{f.name}'] * len(w)
        print(f'  {label:<9} {len(files):4d} files -> {len(y) - n_before:5d} windows')
    return np.concatenate(X), np.array(y), np.array(groups)


def split(X, y, groups, mode):
    if mode == 'window':
        X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
        X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp)
        return X_tr, X_va, X_te, y_tr, y_va, y_te

    # By recording: no window of a test recording is seen in training. Classes with
    # very few long recordings (walking/standing/activity) are split by time instead.
    tr, va, te = [], [], []
    rng = np.random.default_rng(SEED)
    for c in range(len(CLASSES)):
        idx = np.flatnonzero(y == c)
        files = np.unique(groups[idx])
        if len(files) >= 10:
            rng.shuffle(files)
            n_te = n_va = max(1, len(files) // 10)
            te_f, va_f = set(files[:n_te]), set(files[n_te:n_te + n_va])
            for i in idx:
                (te if groups[i] in te_f else va if groups[i] in va_f else tr).append(i)
        else:
            for f in files:
                fi = idx[groups[idx] == f]
                a, b = int(len(fi) * 0.8), int(len(fi) * 0.9)
                tr += list(fi[:a]); va += list(fi[a:b]); te += list(fi[b:])
    tr, va, te = map(np.array, (tr, va, te))
    return X[tr], X[va], X[te], y[tr], y[va], y[te]


def build_model(n_class):
    reg = regularizers.l2(1e-4)
    inp = keras.Input(shape=(WIN_SAMPLES, N_FEAT), name='input')
    x = inp
    for filters, kernel, drop in ((64, 7, 0.25), (128, 5, 0.25), (256, 3, None)):
        for _ in range(2):
            x = layers.Conv1D(filters, kernel, padding='same', kernel_regularizer=reg)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
        if drop is not None:
            x = layers.MaxPooling1D(2)(x)
            x = layers.Dropout(drop)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.40)(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=reg)(x)
    x = layers.Dropout(0.30)(x)
    out = layers.Dense(n_class, activation='softmax', name='output')(x)
    return keras.Model(inp, out, name='fall_detect_1dcnn')


def plot_confusion(y_true, y_pred, title, path, cmap):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))), annot=True, fmt='d',
                cmap=cmap, xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def to_int8(model, X_train):
    def representative():
        for i in np.random.choice(len(X_train), size=min(200, len(X_train)), replace=False):
            yield [X_train[i:i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def predict_int8(tflite_model, X):
    interp = tf.lite.Interpreter(model_content=tflite_model)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    preds = []
    for i in range(len(X)):
        interp.set_tensor(inp['index'], quantize(X[i:i + 1], *inp['quantization']))
        interp.invoke()
        preds.append(int(np.argmax(interp.get_tensor(out['index'])[0])))
    return np.array(preds)


def write_header(mean, std, path):
    fmt = lambda v: ', '.join(f'{x:.8f}f' for x in v)
    path.write_text(
        '#pragma once\n\n'
        '/* Per-feature z-score parameters computed on the training set (training/train.py). */\n\n'
        f'#define NORM_N_FEATURES {N_FEAT}\n\n'
        f'static const float NORM_MEAN[NORM_N_FEATURES] = {{\n    {fmt(mean)}\n}};\n\n'
        f'static const float NORM_STD[NORM_N_FEATURES] = {{\n    {fmt(std)}\n}};\n',
        encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--split', choices=['window', 'file'], default='window',
                    help='window: random split of windows (default, as reported); file: by recording')
    ap.add_argument('--install', action='store_true', help='copy model and header into the firmware')
    args = ap.parse_args()

    seed_everything(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)

    print('[1] loading dataset')
    X, y, groups = load_dataset()
    print(f'    {len(X)} windows, class counts {dict(Counter(CLASSES[i] for i in y))}')

    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X, y, groups, args.split)
    print(f'[2] split ({args.split}): train {len(X_tr)}, val {len(X_va)}, test {len(X_te)}')

    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-8
    X_tr, X_va, X_te = [(a - mean) / std for a in (X_tr, X_va, X_te)]
    np.save(OUTPUT_DIR / 'norm_mean.npy', mean)
    np.save(OUTPUT_DIR / 'norm_std.npy', std)

    n_class = len(CLASSES)
    model = build_model(n_class)
    model.summary()
    weights = compute_class_weight('balanced', classes=np.arange(n_class), y=y_tr)
    model.compile(optimizer=keras.optimizers.Adam(args.lr), loss='categorical_crossentropy', metrics=['accuracy'])

    print('[3] training')
    hist = model.fit(
        X_tr, keras.utils.to_categorical(y_tr, n_class),
        validation_data=(X_va, keras.utils.to_categorical(y_va, n_class)),
        epochs=args.epochs, batch_size=args.batch, class_weight=dict(enumerate(weights)), verbose=2,
        callbacks=[
            callbacks.ModelCheckpoint(OUTPUT_DIR / 'best_model.keras', monitor='val_accuracy', save_best_only=True),
            callbacks.EarlyStopping(monitor='val_accuracy', patience=args.patience, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6),
        ])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ('accuracy', 'loss')):
        ax.plot(hist.history[key], label=f'train_{key}')
        ax.plot(hist.history[f'val_{key}'], label=f'val_{key}')
        ax.set_title(key.capitalize())
        ax.legend()
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'training_curves.png', dpi=120)
    plt.close(fig)

    print('[4] float32 evaluation')
    y_pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
    acc_f32 = float(np.mean(y_pred == y_te))
    print(classification_report(y_te, y_pred, labels=range(n_class), target_names=CLASSES, zero_division=0))
    plot_confusion(y_te, y_pred, 'float32 model (test set)', OUTPUT_DIR / 'confusion_matrix_float32.png', 'Blues')

    print('[5] INT8 conversion and evaluation')
    tflite_model = to_int8(model, X_tr)
    (OUTPUT_DIR / 'model_int8.tflite').write_bytes(tflite_model)
    y_q = predict_int8(tflite_model, X_te)
    acc_i8 = float(np.mean(y_q == y_te))
    print(classification_report(y_te, y_q, labels=range(n_class), target_names=CLASSES, zero_division=0))
    plot_confusion(y_te, y_q, 'INT8 TFLite (test set)', OUTPUT_DIR / 'confusion_matrix_int8.png', 'Oranges')

    write_header(mean.flatten(), std.flatten(), OUTPUT_DIR / 'norm_params.h')
    if args.install:
        shutil.copy(OUTPUT_DIR / 'model_int8.tflite', FIRMWARE_MODEL_DIR / 'model' / 'model_int8.tflite')
        shutil.copy(OUTPUT_DIR / 'norm_params.h', FIRMWARE_MODEL_DIR / 'include' / 'norm_params.h')
        print(f'    installed into {FIRMWARE_MODEL_DIR}')

    print(f'\nfloat32 accuracy {acc_f32 * 100:.2f} %, INT8 accuracy {acc_i8 * 100:.2f} %, '
          f'model {len(tflite_model) / 1024:.1f} KB')


if __name__ == '__main__':
    main()
