"""IMU dataset recorder: TCP server for the data-collection firmware (CONFIG_FALL_APP_DATA_COLLECT).

Continuous labels (walking, standing, activity) are recorded into one CSV for a fixed duration.
Falls are recorded as short segments: press Enter, perform the fall, the segment closes after
--fall-seconds. Files are written to dataset/<label>/<label>_<timestamp>[_<n>].csv.

    python collect_data.py --label walking --minutes 10
    python collect_data.py --label fall --fall-seconds 2
"""
import argparse
import csv
import queue
import socket
import sys
import threading
import time
from datetime import datetime

from imu_common import CLASSES, DATASET_DIR, FEATURES, parse_line

FIELDS = ['seq', 't_ms'] + FEATURES
CLIENT_TIMEOUT_S = 3.0


class Recorder:
    def __init__(self, label):
        self.dir = DATASET_DIR / label
        self.dir.mkdir(parents=True, exist_ok=True)
        self.label = label
        self.file = None
        self.writer = None
        self.rows = 0
        self.bad = 0
        self.last_seq = None
        self.gaps = 0

    def open(self, index=None):
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        name = f'{self.label}_{ts}' + (f'_{index:03d}' if index is not None else '') + '.csv'
        self.path = self.dir / name
        self.file = open(self.path, 'w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow(FIELDS)
        self.rows = 0
        print(f'[CSV] recording -> {self.path}')

    def close(self):
        if self.file:
            self.file.close()
            print(f'[CSV] closed {self.path.name}: {self.rows} rows, {self.gaps} sequence gaps, {self.bad} bad lines')
        self.file = self.writer = None

    def write(self, parts):
        seq = int(parts[0])
        if self.last_seq is not None and seq != self.last_seq + 1:
            self.gaps += 1
        self.last_seq = seq
        if self.writer:
            self.writer.writerow(parts)
            self.rows += 1


def stdin_reader(events):
    for line in sys.stdin:
        events.put(line.strip().lower())


def serve(args):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    srv.settimeout(1.0)
    print(f'[TCP] listening on {args.host}:{args.port}, label "{args.label}"')

    rec = Recorder(args.label)
    is_fall = args.label == 'fall'
    events = queue.Queue()
    if is_fall:
        threading.Thread(target=stdin_reader, args=(events,), daemon=True).start()
        print('[FALL] press Enter to record a segment, type q + Enter to quit')

    client, buf = None, ''
    t_first = None
    seg_start = None
    fall_index = 0
    try:
        while True:
            if is_fall and seg_start is None:
                try:
                    cmd = events.get_nowait()
                    if cmd == 'q':
                        break
                    fall_index += 1
                    rec.open(fall_index)
                    seg_start = time.monotonic()
                    print(f'[FALL] segment #{fall_index}: perform the fall now')
                except queue.Empty:
                    pass

            if client is None:
                try:
                    client, addr = srv.accept()
                    client.settimeout(CLIENT_TIMEOUT_S)
                    rec.last_seq = None
                    print(f'[TCP] device connected from {addr[0]}')
                    if not is_fall and rec.file is None:
                        rec.open()
                except socket.timeout:
                    continue

            try:
                data = client.recv(4096)
                if not data:
                    raise ConnectionError('closed by device')
            except (socket.timeout, OSError, ConnectionError) as e:
                print(f'[TCP] link lost: {e}')
                client.close()
                client, buf = None, ''
                continue

            buf += data.decode('utf-8', errors='replace')
            *lines, buf = buf.split('\n')
            for line in lines:
                parts = parse_line(line)
                if parts is None:
                    rec.bad += 1
                    continue
                if is_fall and seg_start is None:
                    continue                      # between fall segments: discard
                rec.write(parts)
                t_first = t_first or time.monotonic()

            if is_fall and seg_start is not None and time.monotonic() - seg_start >= args.fall_seconds:
                rec.close()
                seg_start = None
                print('[FALL] done, press Enter for the next segment or q to quit')
            if not is_fall and t_first and time.monotonic() - t_first >= args.minutes * 60:
                print(f'[TIME] {args.minutes} min recorded')
                break
    except KeyboardInterrupt:
        print('\n[SYS] stopped')
    finally:
        rec.close()
        if client:
            client.close()
        srv.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--label', required=True, choices=CLASSES)
    ap.add_argument('--minutes', type=float, default=5.0, help='duration for continuous labels')
    ap.add_argument('--fall-seconds', type=float, default=2.0, help='length of one fall segment')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=5005)
    serve(ap.parse_args())


if __name__ == '__main__':
    main()
