# ESP32-S3 Fall Detection

[![ci](https://github.com/mdnam-2004/esp32-fall-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/mdnam-2004/esp32-fall-detection/actions/workflows/ci.yml)

Wearable fall detector that runs an INT8 1D-CNN on an ESP32-S3. A 6-axis IMU is sampled
at 200 Hz, a 2 s window is classified every second into **walking / standing / activity / fall**,
and a detected fall lights an LED, pushes an alert to a live web dashboard and stores a 5 s
audio clip from a MEMS microphone that can be played back from the browser.

The repository covers the whole pipeline: data-collection firmware, PC recording tools,
model training and quantisation, and the on-device inference firmware.

## Features

- On-device inference with TensorFlow Lite Micro + ESP-NN (INT8, ~1 Hz, model and buffers in PSRAM)
- 5-vote majority filter for the displayed class, probability threshold for the fall alarm
- WebSocket dashboard served from SPIFFS: class probabilities, history, sensor health, audio playback
- 5 s audio ring buffer (INMP441, 16 kHz) frozen into a WAV clip on each fall, 10 s cooldown
- Separate data-collection firmware that streams raw IMU samples to a PC over TCP
- Training script that exports the INT8 model and the normalisation header straight into the firmware

## Fault handling

| Condition | Detection | Response |
| --- | --- | --- |
| MPU-6050 absent at boot | `WHO_AM_I` reads 0x00 / 0xFF | IMU marked faulted, recovery loop starts, firmware keeps running |
| IMU read errors / stuck bus | 20 consecutive failed or all-0 / all-0xFFFF frames (100 ms) | Window discarded (never spans a gap), I2C bus reset + re-init every 1 s, all LEDs blink, dashboard shows "Sensor fault" |
| Microphone missing or silent | Init failure, or no I2S data for 2 s | Detection continues without audio, dashboard shows "Mic: unavailable" |
| Model load failure | Schema / tensor type / size checks | All LEDs blink, firmware halts with a log message |
| Wi-Fi not configured or lost | Empty SSID, disconnect event | Inference and LEDs keep running; reconnect with 1 to 30 s exponential back-off |
| Data-collection link down | `send()` error, server unreachable | Sampler never blocks; samples are dropped and counted, socket reconnects every 2 s |
| Dashboard / audio memory | Allocation or queue failure | Message or clip freed, request answered with an HTTP error |

## System architecture

```mermaid
flowchart LR
    subgraph Sensors
        IMU["MPU-6050<br/>±16 g, ±2000 dps"]
        MIC["INMP441<br/>I2S, 16 kHz"]
    end
    subgraph ESP32-S3
        S["sampler task<br/>200 Hz, core 1"]
        W[("2 s window<br/>PSRAM")]
        I["inference task<br/>INT8 1D-CNN, core 0"]
        A["audio task<br/>5 s ring buffer"]
        L["LED task"]
        H["HTTP + WebSocket<br/>server"]
    end
    IMU -- I2C 400 kHz --> S --> W --> I
    MIC -- I2S --> A
    I --> L
    I -- fall --> A
    I -- JSON 1 Hz --> H
    A -- WAV clip --> H
    H -- Wi-Fi --> B["Browser dashboard"]
```

### Inference pipeline

```mermaid
flowchart LR
    R["400 x 6 raw samples<br/>(ax, ay, az, gx, gy, gz)"] --> N["z-score<br/>(norm_params.h)"] --> Q["int8 quantise"] --> M["1D-CNN<br/>3 conv stages + GAP"] --> P["softmax<br/>4 classes"]
    P --> V["5-vote majority<br/>(display, LEDs)"]
    P --> T{"p(fall) ≥ 60 %"}
    T -- rising edge --> F["alert + audio clip"]
```

### Model development workflow

```mermaid
flowchart LR
    DC["Flash data-collection<br/>firmware"] --> CD["collect_data.py<br/>TCP recorder"] --> DS[("dataset/&lt;label&gt;/*.csv")]
    DS --> TR["train.py<br/>train, quantise, evaluate"] --> OUT["model_int8.tflite<br/>norm_params.h"]
    OUT -- "--install" --> FW["Inference firmware"]
    OUT --> LT["live_test.py<br/>PC-side check"]
```

## Hardware

### Bill of materials

| Qty | Part | Notes |
| --- | --- | --- |
| 1 | ESP32-S3-DevKitC-1 N16R8 | 16 MB flash, 8 MB octal PSRAM (required for the tensor arena and audio buffer) |
| 1 | MPU-6050 module (GY-521) | 3-axis accelerometer + 3-axis gyroscope, I2C |
| 1 | INMP441 module | I2S MEMS microphone, L/R pin tied to GND (left slot) |
| 4 | 5 mm LED | One per class |
| 4 | 220 Ω resistor | LED series resistors |
| 1 | Breadboard or perfboard, jumper wires | |
| 1 | USB-C cable or 5 V power bank | Power and flashing |

### Pinout

| Signal | ESP32-S3 GPIO | Peripheral |
| --- | --- | --- |
| MPU-6050 SDA | 20 | I2C0 |
| MPU-6050 SCL | 21 | I2C0 |
| INMP441 SCK (BCLK) | 16 | I2S1 |
| INMP441 WS (LRCLK) | 17 | I2S1 |
| INMP441 SD (data) | 15 | I2S1 |
| LED walking | 4 | GPIO |
| LED standing | 5 | GPIO |
| LED activity | 6 | GPIO |
| LED fall | 7 | GPIO |

MPU-6050 and INMP441 run from 3.3 V. The MPU-6050 AD0 pin is left low (address 0x68).

## Repository layout

```
esp32-fall-detection/
├── firmware/                     ESP-IDF project (ESP32-S3)
│   ├── main/
│   │   ├── fall_main.c           inference application
│   │   ├── data_collect_main.c   IMU streaming application
│   │   ├── imu_bus.c/.h          shared I2C bus, MPU-6050 setup and recovery
│   │   ├── wifi_sta.c/.h         station mode with back-off reconnect
│   │   ├── web_server.c/.h       HTTP, WebSocket and WAV endpoint
│   │   ├── web/                  dashboard (SPIFFS image)
│   │   └── Kconfig.projbuild     mode, Wi-Fi, threshold, collector address
│   ├── components/
│   │   ├── mpu_6050/             IMU driver
│   │   ├── inmp441/              I2S microphone driver
│   │   └── fall_model/           TFLM wrapper, model_int8.tflite, norm_params.h
│   ├── partitions.csv            13.5 MB app + 2.4 MB SPIFFS
│   └── sdkconfig.defaults
└── training/
    ├── imu_common.py             classes, features, CSV parsing, quantisation
    ├── collect_data.py           TCP dataset recorder
    ├── train.py                  training, INT8 conversion, evaluation, export
    ├── live_test.py              PC-side live test of the INT8 model
    ├── dataset/                  recorded CSV files, one folder per class
    └── output/                   trained model, normalisation, training curves
```

## Getting started

### 1. Build and flash the inference firmware

Requires ESP-IDF 5.3 or newer (CI builds with v5.5.1).

```bash
cd firmware
idf.py set-target esp32s3
idf.py menuconfig        # Fall detector -> Wi-Fi SSID / password, alarm threshold
idf.py build flash monitor
```

Wi-Fi credentials live only in the local `sdkconfig`, which is git-ignored. Without an SSID the
device still classifies and drives the LEDs; only the dashboard is unavailable. Once connected,
the monitor prints the IP address: open `http://<device-ip>/` in a browser.

### 2. Record new data (optional)

Select **Fall detector -> Firmware mode -> Data collection** in menuconfig, set the PC IP address
and port, then flash. On the PC:

```bash
cd training
pip install -r requirements.txt
python collect_data.py --label walking --minutes 10
python collect_data.py --label fall --fall-seconds 2     # Enter = record one fall, q = quit
```

### 3. Train and deploy

```bash
python train.py --install      # writes output/ and copies the model + header into firmware/
python live_test.py            # optional: check the INT8 model on live data before flashing
```

Then switch the firmware back to inference mode and rebuild.

## Dataset

Recorded at 200 Hz, columns
`seq, t_ms, ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps`.

| Class | Recordings | Samples | Duration |
| --- | ---: | ---: | ---: |
| walking | 4 | 236 k | ~20 min |
| standing | 2 | 240 k | ~20 min |
| activity | 2 | 240 k | ~20 min |
| fall | 600 | 239 k | 600 falls × 2 s |

Windows are 2 s long. Continuous classes are cut with a 2 s stride; each fall recording holds one 2 s event (1 s stride when longer).

## Results

1D-CNN, 3 stages of two Conv1D layers with batch normalisation, global average pooling,
dense 128, softmax. Full-integer INT8 quantisation with a representative dataset.

| Model | Test accuracy | Fall recall | Fall precision |
| --- | ---: | ---: | ---: |
| float32 (Keras) | 98.9 % (259 / 262) | 98.8 % | 98.8 % |
| INT8 (TFLite, on-device) | 97.3 % (255 / 262) | 98.8 % | 95.3 % |

INT8 confusion matrix on the test set (rows: true class, columns: predicted):

| | walking | standing | activity | fall |
| --- | ---: | ---: | ---: | ---: |
| **walking** | 55 | 0 | 1 | 3 |
| **standing** | 0 | 60 | 0 | 0 |
| **activity** | 1 | 0 | 58 | 1 |
| **fall** | 0 | 0 | 1 | 82 |

![Training curves](training/output/training_curves.png)

**Limitations.** The figures above come from a random split of windows (`--split window`).
Windows cut from the same long walking / standing / activity recording can land in both the
training and the test set, so the numbers are optimistic. `python train.py --split file` keeps
each recording in a single set. The dataset also comes from a small number of people and
sessions. Treat the model as a prototype, not a validated medical device.

## License

MIT, see [LICENSE](LICENSE).
