"""Constants and helpers shared by the recording, training and live-test scripts.

CLASSES order is the model output order and must match firmware/components/fall_model.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / 'dataset'
OUTPUT_DIR = ROOT / 'output'

CLASSES = ['walking', 'standing', 'activity', 'fall']
FALL_IDX = CLASSES.index('fall')
FEATURES = ['ax_g', 'ay_g', 'az_g', 'gx_dps', 'gy_dps', 'gz_dps']
SAMPLE_HZ = 200
WIN_SAMPLES = 400          # 2 s
N_FEAT = len(FEATURES)


def parse_line(line):
    """Validate one '<seq>,<t_ms>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>' line.

    Returns the 8 string fields, or None for a malformed line."""
    parts = line.strip().split(',')
    if len(parts) < 8:
        return None
    parts = parts[:8]
    try:
        int(parts[0])
        int(parts[1])
        [float(x) for x in parts[2:]]
    except ValueError:
        return None
    return parts


def quantize(x, scale, zero_point):
    """Float -> int8 with rounding and saturation (same as the firmware)."""
    return np.clip(np.round(x / scale) + zero_point, -128, 127).astype(np.int8)
