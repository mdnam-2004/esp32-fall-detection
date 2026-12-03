"""Live test of the INT8 model on the PC with data streamed by the data-collection firmware.

Runs the same pipeline as the device (2 s window, 1 s stride, z-score, int8 quantisation,
5-vote majority) so a model can be checked before it is flashed.

    python live_test.py [--port 5005] [--threshold 0.6]
"""
import argparse
import os
import socket
import time
from collections import Counter, deque

import numpy as np

from imu_common import CLASSES, FALL_IDX, N_FEAT, OUTPUT_DIR, SAMPLE_HZ, WIN_SAMPLES, parse_line, quantize

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import tensorflow as tf  # noqa: E402

VOTE_WINDOW = 5
COLORS = {'walking': '\033[92m', 'standing': '\033[94m', 'activity': '\033[93m', 'fall': '\033[91m'}
RESET = '\033[0m'


class Int8Model:
    def __init__(self, out_dir=OUTPUT_DIR):
        self.interp = tf.lite.Interpreter(model_path=str(out_dir / 'model_int8.tflite'))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.mean = np.load(out_dir / 'norm_mean.npy').reshape(1, 1, N_FEAT)
        self.std = np.load(out_dir / 'norm_std.npy').reshape(1, 1, N_FEAT)

    def predict(self, window):
        x = (window.reshape(1, WIN_SAMPLES, N_FEAT) - self.mean) / self.std
        self.interp.set_tensor(self.inp['index'], quantize(x, *self.inp['quantization']))
        self.interp.invoke()
        scale, zero = self.out['quantization']
        return (self.interp.get_tensor(self.out['index'])[0].astype(np.float32) - zero) * scale


def bars(probs, width=30):
    lines = []
    for name, p in zip(CLASSES, np.clip(probs, 0, 1)):
        n = int(p * width)
        lines.append(f'  {name:>8} {COLORS[name]}{"█" * n}{"░" * (width - n)}{RESET} {p * 100:5.1f}%')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=5005)
    ap.add_argument('--stride', type=int, default=SAMPLE_HZ, help='samples between inferences')
    ap.add_argument('--threshold', type=float, default=0.6, help='fall probability threshold')
    args = ap.parse_args()

    model = Int8Model()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f'[TCP] waiting for the device on {args.host}:{args.port}')

    try:
        while True:
            client, addr = srv.accept()
            client.settimeout(3.0)
            print(f'[TCP] device {addr[0]} connected')
            buf, window = '', deque(maxlen=WIN_SAMPLES)
            votes, since, count = deque(maxlen=VOTE_WINDOW), 0, 0
            try:
                while True:
                    data = client.recv(4096)
                    if not data:
                        break
                    buf += data.decode('utf-8', errors='replace')
                    *lines, buf = buf.split('\n')
                    for line in lines:
                        parts = parse_line(line)
                        if parts is None:
                            continue
                        window.append([float(v) for v in parts[2:]])
                        since += 1
                        if len(window) < WIN_SAMPLES or since < args.stride:
                            continue
                        since = 0
                        t0 = time.perf_counter()
                        probs = model.predict(np.asarray(window, dtype=np.float32))
                        ms = (time.perf_counter() - t0) * 1000
                        idx = int(np.argmax(probs))
                        votes.append(idx)
                        vote = Counter(votes).most_common(1)[0][0]
                        count += 1
                        print(f'\n#{count}  {ms:.1f} ms\n{bars(probs)}\n  -> {CLASSES[idx]}, vote {CLASSES[vote]}')
                        if idx == FALL_IDX and probs[idx] >= args.threshold:
                            print(f'  {COLORS["fall"]}FALL DETECTED ({probs[idx] * 100:.1f}%){RESET}')
            except (socket.timeout, OSError) as e:
                print(f'[TCP] link lost: {e}')
            finally:
                client.close()
    except KeyboardInterrupt:
        print('\n[SYS] stopped')
    finally:
        srv.close()


if __name__ == '__main__':
    main()
