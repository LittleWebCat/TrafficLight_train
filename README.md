# TLNet: small traffic-light detector

TLNet finds traffic lights in a front-camera image and reads their state, **red, yellow, green or other**, in one pass.
It is built to find small lights, down to about 10 px tall, has 0.79 M parameters (5.6 GFLOPs), and is exported to ONNX for TensorRT
on an NVIDIA Jetson AGX Thor.

This repository holds the whole training process: semi-automatic labelling of recorded drives, dataset building,
training, testing and export.

## Results

Held-out test split of the sunny drive: 671 images, 2,739 hand-checked boxes, box match at IoU 0.5.

| Class | Boxes | AP50 | Recall < 12 px | 12–16 px | 16–30 px | > 30 px |
|---|---|---|---|---|---|---|
| red | 1,143 | 0.976 | 0.70 | 0.93 | (none) | 1.00 |
| green | 529 | 0.927 | 0.64 | 0.71 | 0.85 | 1.00 |
| other | 1,061 | 0.916 | 0.58 | 0.79 | 0.96 | 0.97 |

Recall at confidence 0.25. Yellow has only 6 test boxes, so it is not evaluated. No red light was called green, and at
most one green light was called red.

## Pipeline

```
recording -> 1 propose -> 2 track -> 3 label -> 4 build -> train -> ONNX -> TensorRT on the Thor
```

| Step | Script | What it does |
|---|---|---|
| 1. Propose | `teacher_detect.py` | On every 2nd frame, YOLO11x (full frame at 1280 px, plus two 2x-upscaled tiles of the top of the image for 10–20 px lights) and RT-DETR-X (1024 px) detect COCO "traffic light". Weighted box fusion merges their boxes. |
| 2. Track | `tracks_colour.py` | Links boxes over time (constant-velocity prediction, Hungarian matching), keeps tracks seen at least 4 times, fills gaps of up to 4 frames, and adds a lamp-colour hint. |
| 3. Label | `label_tool.py` | Local web page. Label each track as red, yellow, green, unlit, back/side, pedestrian, not a light or skip; split it where the colour changes; draw lights the teachers missed. |
| 3a. Pre-fill | `model_prelabel.py` | A trained TLNet pre-fills every track, so labelling becomes checking. |
| 3b. VLM (optional) | `vlm_colour.py` | Qwen3-VL-8B judges each track. Used only for tracks without a hand label. |
| 4. Build | `build_dataset.py` | YOLO-format images (the top 448 rows of each frame) and labels. Unlit, back/side and pedestrian become `other`; not-a-light becomes background; frames without lights are added as negatives (25 %). Split by time in 6 s blocks: 80 % train, 10 % val, 10 % test. |
| Combine | `combine_datasets.py` | One `data.yaml` over several drives; each drive keeps its own split. |
| Train | `train.py` | Trains TLNet, then scores the test split (`test_metrics.json`). |
| Export | `export_onnx.py` | Fixed-size ONNX, 1 x 3 x 448 x 1024, FP32. |
| Check | `review_sheet.py`, `label_progress.py` | Contact sheets of crops per label; labelling progress. |

```bash
# 1-2: boxes and tracks (<rec> = recording folder with cameras.csv and cameras/<camera>/*.jpg)
python code/teacher_detect.py --recording <rec> --out data/labels/<drive>
python code/tracks_colour.py --dataset data/labels/<drive> --recording <rec>

# 3: label by hand at http://localhost:8765, optionally pre-filled by a trained model
python code/model_prelabel.py --dataset data/labels/<drive> --recording <rec> --weights results/<run>/weights/best.pt
python code/label_tool.py --dataset data/labels/<drive> --recording <rec>

# 4: dataset; a short drive can go wholly into one split with --split train (or test)
python code/build_dataset.py --dataset data/labels/<drive> --recording <rec> --chunk-s 6
python code/combine_datasets.py --out data/combined/all data/labels/<drive1> data/labels/<drive2>

# train, test, export
python code/train.py --data data/combined/all/data.yaml --scale n --batch 16 --name tlnet_n
python code/export_onnx.py --weights results/tlnet_n/weights/best.pt

# on the Thor (an engine only runs on the GPU and TensorRT version that built it)
/usr/src/tensorrt/bin/trtexec --onnx=tlnet_n.onnx --fp16 --saveEngine=tlnet_n_fp16.engine --memPoolSize=workspace:256
```

## Model

`code/tlnet.yaml`: YOLO11 blocks at nano width, changed for small objects.

- **Full-resolution input strip.** The network sees the top 1024 x 448 rows of the 1024 x 768 image, with no resize;
  99 % of the lights end above row 343.
- **No stride-32 stage.** Detection heads run at strides 8 and 16 only (56 x 128 + 28 x 64 = 8,960 candidates).
- **Context at stride 16.** SPPF and C2PSA attention see the pole, housing and back plate around a lamp.
- **Start weights.** Layers 0–6 start from YOLO11n's COCO weights.

| | |
|---|---|
| Input `images` | 1 x 3 x 448 x 1024 float32: top 448 rows of the frame, RGB, scaled to 0–1, no letterbox |
| Output `output0` | 1 x 8 x 8960: box (cx, cy, w, h in pixels) and 4 sigmoid scores (red, yellow, green, other) |
| Post-processing | Not in the model: keep the best class score >= 0.25, then per-class NMS at IoU 0.6 |

## Data

Front narrow camera (1024 x 768, 30 fps, 41° horizontal field of view), three daytime drives. All 1,135 tracks were
checked by hand, and 874 track segments were rejected as not lights.

| Drive | Conditions | Images |
|---|---|---|
| 20261126_102933 (10 min) | sunny morning | 5,549 train / 637 val / 671 test |
| 20261128_160612 | overcast afternoon | 198 train |
| 20261128_160831 | overcast, 2 min later | 297 train |

Training set: 6,044 images with 21,670 boxes (8,485 red, 207 yellow, 4,202 green, 8,776 other).

## Training

Ultralytics 8.3.81, 150 epochs, image size 1024 (strips letterboxed), batch 16, learning rate 0.01 with cosine decay;
about 2 h on an RTX 4080 SUPER. The augmentation keeps colours true:

- hue shift off, because it turns red into yellow or green;
- saturation ±40 % and brightness ±35 %;
- scale 0.6–1.4, translation 10 % and horizontal flip;
- mosaic, switched off for the last 15 epochs.

## Model history

| Run | Trained on | Note |
|---|---|---|
| `tlnet_n_part1` | first 4.5 min of the sunny drive | pre-filled the rest of the labels; test mAP50 0.866 |
| `tlnet_n_full` | whole sunny drive | test mAP50 0.947, but on the overcast drives it called only 22 % of red lights red |
| `tlnet_n_all3` | + two overcast drives | 96 % of overcast reds called red (these drives are in training) |
| `tlnet_n_all3y` | same, one yellow arrow relabelled | **current model**, best epoch 129 of 150 |

## Limits

- **Distant lights.** Only 58–70 % of lights below 12 px are found, so require a light in several frames before acting on it.
- **Single-frame colour errors.** For example, 10 "other" lights were called green, so smooth the state over time.
- **Yellow is weak.** Its 207 training boxes come from a few moments of one drive.
- **Narrow coverage.** Daytime, one camera; night, rain and low sun are untested. Both overcast drives are in training,
  so overcast light has no independent test.
- **Label gaps.** About 90 % of the second half of the sunny drive was accepted from pre-filled guesses, and about 40
  signal heads that no track found are unlabelled, so they count as background.

## Setup

Python 3.12 with a CUDA GPU:

```bash
pip install -r requirements.txt
```

Put the Ultralytics weights `yolo11x.pt`, `rtdetr-x.pt` (teachers) and `yolo11n.pt` (start weights) in `models/`. The
optional VLM step also needs `Qwen3-VL-8B-Instruct` from Hugging Face in `models/`. Recordings, labels, weights and
training runs (`data/`, `models/`, `results/`) are not part of this repository.

## License note

Training uses Ultralytics (AGPL-3.0) and its YOLO11n start weights. Check what this means for deploying a trained model.
