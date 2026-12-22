#!/usr/bin/env python3
"""Traffic-light labelling, stage 1: high-accuracy offline box proposals on a camera recording.

For every --step-th frame of one camera of a CameraSetup recording (cameras.csv + cameras/<camera>/*.jpg) runs
  * YOLO11x (COCO 'traffic light') at 1280 px on the full frame, and again on two overlapping tiles of the top
    of the image upscaled 2x (lights 10-20 px tall are found there),
  * RT-DETR-X (COCO 'traffic light') at 1024 px,
  * optionally the old light-state model (red / yellow / green boxes; a TensorRT engine built on the Thor, so it
    is skipped on any other machine; it is one of four box sources and not needed for colour),
and fuses them with weighted box fusion. A fused box keeps its sources and the state model's colour vote. Nothing is
decided here: stage 2 (tracks_colour.py) removes one-off boxes by tracking, and stage 3 (vlm_colour.py) labels colour.

  python code/teacher_detect.py --recording data/recording_20261126_102933 [--camera front_narrow] [--step 2]
      [--out data/labels/20261126_102933]     (resumes: frames already in the output are skipped)
"""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

BUNDLE = Path(__file__).resolve().parents[1]
TL_COCO = 9
SOURCES = ('y11x', 'y11x_tiles', 'rtdetr', 'state')
WEIGHT = {'y11x': 1.0, 'y11x_tiles': 1.0, 'rtdetr': 0.8, 'state': 0.8}


def read_jsonl(path):
    """Records of a JSON-lines file; a line cut off by a crash or power loss is skipped."""
    out = []
    for line in Path(path).open():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def fuse(boxes, thr=0.45):
    """Weighted box fusion: boxes [(x0, y0, x1, y1, conf, source, colour)] -> clusters with averaged boxes."""
    clusters = []
    for b in sorted(boxes, key=lambda b: -b[4] * WEIGHT[b[5]]):
        best = max(clusters, key=lambda c: iou(c['box'], b), default=None)
        if best is not None and iou(best['box'], b) >= thr:
            best['members'].append(b)
            w = np.array([m[4] * WEIGHT[m[5]] for m in best['members']])
            best['box'] = list((np.array([m[:4] for m in best['members']]) * w[:, None]).sum(0) / w.sum())
        else:
            clusters.append({'box': list(b[:4]), 'members': [b]})
    out = []
    for c in clusters:
        conf = {}
        for m in c['members']:
            conf[m[5]] = max(conf.get(m[5], 0.0), m[4])
        colours = {}
        for m in c['members']:
            if m[6]:
                colours[m[6]] = max(colours.get(m[6], 0.0), m[4])
        out.append({'box': [round(v, 1) for v in c['box']], 'conf': {k: round(v, 3) for k, v in conf.items()},
                    'score': round(sum(conf.values()) / len(SOURCES), 3), 'state_colour': colours or None})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--camera', default='front_narrow')
    parser.add_argument('--step', type=int, default=2, help='every n-th frame (30 fps camera)')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--top-rows', type=int, default=476, help='tiles cover the image above this row')
    parser.add_argument('--models', type=Path, default=BUNDLE / 'models')
    parser.add_argument('--state-model', type=Path, default=BUNDLE / 'models/traffic_light_state_fp32.engine',
                        help='optional; skipped when missing or not loadable (TensorRT engines only run on the GPU they were built on)')
    args = parser.parse_args()
    from ultralytics import RTDETR, YOLO
    out_dir = args.out or BUNDLE / 'data/labels' / args.recording.name.replace('recording_', '')
    out_dir.mkdir(parents=True, exist_ok=True)
    role = args.camera.replace('_', ' ')
    frames = [r for r in csv.DictReader((args.recording / 'cameras.csv').open()) if r['camera'] == role][::args.step]
    done = set()
    out_file = out_dir / 'teacher_boxes.jsonl'
    if out_file.exists():
        done = {r['file'] for r in read_jsonl(out_file)}
    y11x = YOLO(str(args.models / 'yolo11x.pt'))
    rtdetr = RTDETR(str(args.models / 'rtdetr-x.pt'))
    state = None
    if args.state_model and args.state_model.exists():
        try:
            state = YOLO(str(args.state_model), task='detect')
            state.predict(np.zeros((768, 1024, 3), np.uint8), imgsz=640, verbose=False)
        except Exception as e:  # e.g. an engine built for another GPU
            print(f'light-state model not used ({type(e).__name__}: {e}); three box sources remain', flush=True)
            state = None
    t0, n = time.time(), 0
    with out_file.open('a') as f:
        for r in frames:
            if r['file'] in done:
                continue
            im = cv2.imread(str(args.recording / r['file']))
            h, w = im.shape[:2]
            boxes = []
            res = y11x.predict(im, imgsz=1280, conf=0.08, classes=[TL_COCO], half=True, verbose=False)[0]
            boxes += [(*b, c, 'y11x', None) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
            top = min(args.top_rows, h)
            tw = int(w * 0.56)
            for x0 in (0, w - tw):  # two overlapping tiles of the top, 2x
                tile = cv2.resize(im[:top, x0:x0 + tw], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                res = y11x.predict(tile, imgsz=1280, conf=0.08, classes=[TL_COCO], half=True, verbose=False)[0]
                for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                    bx = [b[0] / 2 + x0, b[1] / 2, b[2] / 2 + x0, b[3] / 2]
                    cut = (x0 == 0 and bx[2] >= tw - 3) or (x0 > 0 and bx[0] <= x0 + 3) or bx[3] >= top - 3
                    if not cut:  # a light cut by a tile's inner edge is whole in the other tile or the full frame
                        boxes.append((*bx, c, 'y11x_tiles', None))
            res = rtdetr.predict(im, imgsz=1024, conf=0.15, classes=[TL_COCO], half=True, verbose=False)[0]
            boxes += [(*b, c, 'rtdetr', None) for b, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
            if state is not None:
                res = state.predict(im, imgsz=640, conf=0.15, verbose=False)[0]
                boxes += [(*b, c, 'state', res.names[int(k)]) for b, c, k in
                          zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())]
            fused = fuse(boxes)
            f.write(json.dumps({'file': r['file'], 'index': int(r['index']), 'stamp_ns': int(r['wall_time_ns']),
                                'size': [w, h], 'boxes': fused}) + '\n')
            n += 1
            if n % 200 == 0:
                f.flush()
                rate = n / (time.time() - t0)
                print(f'{n + len(done)}/{len(frames)} frames, {rate:.1f}/s, '
                      f'{(len(frames) - n - len(done)) / rate / 60:.0f} min left', flush=True)
    print(f'wrote {out_file}')


if __name__ == '__main__':
    main()
