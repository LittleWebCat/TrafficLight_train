#!/usr/bin/env python3
"""Pre-label with a trained TLNet so the labelling is a check, not a start from zero (read by label_tool.py).

Runs the model on every stage-1 frame (the top --roi-rows strip) and writes, in the dataset folder:
  model_boxes.jsonl    every detection: {file, boxes: [[x0, y0, x1, y1, class, conf], ...]}
  model_prelabel.json  tracks:    per stage-2 track, the model's guess of its state over time (replaces the stage-2
                                  lamp-hue guess in the Tracks list) and how well the frames agree with it ('agree', 0-1);
                       proposals: lights the model sees that no track covers, linked over frames into ready-made
                                  drawn lights (Missed lights mode: click one to accept it, x to reject it).
Nothing here is a label: label_tool.py only shows it, and you save (Enter / click) what you checked.

Per track frame the model's evidence is its best box overlapping the tracked box (IoU >= 0.3) of each class; a frame
with no such box points to 'not_light'. A Viterbi pass smooths this into stretches (one switch costs --switch).
Model class 'other' is shown as back_or_side (the common one; change it to unlit / pedestrian by hand).

  python code/model_prelabel.py --dataset data/labels/20261126_102933 --recording /home/adas/Desktop/20261126_102933 \
      --weights results/tlnet_n_part1/weights/best.pt
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

CLASSES = ['red', 'yellow', 'green', 'other']
STATE_OF = {'red': 'red', 'yellow': 'yellow', 'green': 'green', 'other': 'back_or_side'}
GUESS = ['red', 'yellow', 'green', 'back_or_side', 'not_light']  # Viterbi states


def iou_matrix(a, b):
    """IoU of every box in a (n, 4) with every box in b (m, 4)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None, :4], np.asarray(b, float)[None, :, :4]
    w = (np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0])).clip(0)
    h = (np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1])).clip(0)
    inter = w * h
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(b) - inter)


def viterbi(em, switch):
    n, k = em.shape
    score, back = em[0].copy(), np.zeros((n, k), int)
    for i in range(1, n):
        trans = score[:, None] - switch * (1 - np.eye(k))
        back[i] = trans.argmax(0)
        score = trans.max(0) + em[i]
    path = [int(score.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    return path[::-1]


def runs(states):
    out, st = [], 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[st]:
            out.append({'from': st, 'to': i - 1, 'state': states[st]})
            st = i
    return out


def detect(args, frames):
    """Model boxes per stage-1 frame, cached in model_boxes.jsonl (rerun with --redo after retraining)."""
    out_path = args.dataset / 'model_boxes.jsonl'
    if out_path.exists() and not args.redo:
        rows = [json.loads(line) for line in out_path.open()]
        if [r['file'] for r in rows] == frames:
            print(f'using {out_path} (--redo to run the model again)')
            return [r['boxes'] for r in rows]
    if not hasattr(np, "trapz"):  # Ultralytics metrics still call np.trapz, removed in NumPy 2.4
        np.trapz = np.trapezoid
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    load = lambda f: cv2.imread(str(args.recording / f))[:args.roi_rows]
    result, t0 = [], time.time()
    with ThreadPoolExecutor(8) as pool:
        for s in range(0, len(frames), args.batch):
            imgs = list(pool.map(load, frames[s:s + args.batch]))
            for r in model.predict(imgs, imgsz=args.imgsz, conf=args.conf, iou=0.6, half=True, device=args.device,
                                   verbose=False):
                b = r.boxes
                result.append([[*(round(float(v), 1) for v in xy), int(c), round(float(p), 3)]
                               for xy, c, p in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist())])
            if (s // args.batch) % 20 == 0:
                print(f'{s + len(imgs)}/{len(frames)} frames, {(s + len(imgs)) / (time.time() - t0):.0f}/s', flush=True)
    tmp = out_path.with_suffix('.tmp')
    with tmp.open('w') as f:
        for fr, boxes in zip(frames, result):
            f.write(json.dumps({'file': fr, 'boxes': boxes}, separators=(',', ':')) + '\n')
    os.replace(tmp, out_path)
    print(f'wrote {out_path}')
    return result


def guess_tracks(args, data, dets):
    out = {}
    for t in data['tracks']:
        n = len(t['frames'])
        ev = np.zeros((n, 4))  # best model conf per class on each track frame
        seen = np.zeros(n, bool)  # box mostly inside the strip the model looks at
        for i, (k, box) in enumerate(zip(t['fi'], t['boxes'])):
            seen[i] = min(box[3], args.roi_rows) - box[1] >= 0.6 * (box[3] - box[1])
            d = dets[k]
            if d:
                ov = iou_matrix([box], d)[0]
                for j in np.nonzero(ov >= 0.3)[0]:
                    c = d[j][4]
                    ev[i, c] = max(ev[i, c], d[j][5])
        if not seen.any():
            continue  # the model never saw it: keep the stage-2 guess
        em = np.zeros((n, len(GUESS)))
        em[:, :4] = np.log(0.08 + ev)
        em[:, 4] = np.log(0.08 + 0.25 * (1 - ev.max(1)))
        em[~seen] = 0  # no evidence either way
        path = viterbi(em, args.switch)
        states = [GUESS[p] for p in path]
        # agreement: how strongly each seen frame supports the chosen state
        sup = np.where(np.array(path) < 4, ev[np.arange(n), np.minimum(path, 3)], 1 - ev.max(1))
        out[str(t['track'])] = {'first': t['frames'][0], 'n': n, 'segments': runs(states),
                                'agree': round(float(sup[seen].mean()), 3),
                                'det_rate': round(float((ev.max(1)[seen] >= args.conf).mean()), 3)}
    return out


def proposals(args, data, dets):
    """Model boxes no track covers, linked frame to frame into proposed lights."""
    tracked = [[] for _ in data['frames']]
    for t in data['tracks']:
        for k, b in zip(t['fi'], t['boxes']):
            tracked[k].append(b)
    chains, active = [], []
    for k, d in enumerate(dets):
        free = [x for x in d if x[5] >= args.prop_conf]
        if free and tracked[k]:
            ov = iou_matrix(free, tracked[k]).max(1)
            free = [x for x, o in zip(free, ov) if o < 0.3]
        active = [c for c in active if k - c[-1][0] <= args.max_gap]
        used = set()
        if free and active:
            sim = iou_matrix(free, [c[-1][1] for c in active])
            for j, a in sorted(np.ndindex(sim.shape), key=lambda ja: -sim[ja]):
                if sim[j, a] < 0.15:
                    break
                if j in used or active[a][-1][0] == k:
                    continue
                active[a].append((k, free[j]))
                used.add(j)
        for j, x in enumerate(free):
            if j not in used:
                c = [(k, x)]
                chains.append(c)
                active.append(c)
    out = []
    for c in chains:
        if len(c) < args.min_frames:
            continue
        cls = np.array([x[4] for _, x in c])
        conf = np.array([x[5] for _, x in c])
        em = np.full((len(c), 4), np.log(0.05))
        em[np.arange(len(c)), cls] = np.log(0.05 + conf)
        path = viterbi(em, args.switch)
        keys = []
        for i, ((k, x), p) in enumerate(zip(c, path)):
            if i == 0 or i == len(c) - 1 or i % args.key_every == 0 or p != path[i - 1]:
                keys.append({'file': data['frames'][k], 'box': [round(v, 1) for v in x[:4]], 'state': STATE_OF[CLASSES[p]]})
        out.append({'id': f'p{c[0][0]}_{len(out)}', 'conf': round(float(conf.mean()), 3), 'n': len(c), 'keys': keys})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--roi-rows', type=int, default=448)
    parser.add_argument('--imgsz', type=int, default=1024)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--device', default='0')
    parser.add_argument('--conf', type=float, default=0.05, help='lowest model confidence kept')
    parser.add_argument('--switch', type=float, default=3.0, help='log penalty for a change of state between frames')
    parser.add_argument('--prop-conf', type=float, default=0.25, help='lowest confidence for a proposed (untracked) light')
    parser.add_argument('--max-gap', type=int, default=4, help='frames a proposed light may vanish and still be linked')
    parser.add_argument('--min-frames', type=int, default=5, help='shortest proposed light (detections)')
    parser.add_argument('--key-every', type=int, default=4, help='keyframe spacing of a proposed light')
    parser.add_argument('--redo', action='store_true', help='run the model again even if model_boxes.jsonl exists')
    args = parser.parse_args()
    data = json.loads((args.dataset / 'tracks.json').read_text())
    dets = detect(args, data['frames'])
    tracks = guess_tracks(args, data, dets)
    props = proposals(args, data, dets)
    out = args.dataset / 'model_prelabel.json'
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps({'weights': str(args.weights.resolve()), 'time': time.time(), 'tracks': tracks,
                               'proposals': props}, separators=(',', ':')))
    os.replace(tmp, out)
    first = {}
    for g in tracks.values():
        s = g['segments'][0]['state'] if len(g['segments']) == 1 else 'changes'
        first[s] = first.get(s, 0) + 1
    print(f'{sum(len(d) for d in dets)} model boxes; track guesses {first}; '
          f'{sum(g["agree"] < 0.6 for g in tracks.values())} tracks with agreement < 0.6; {len(props)} proposed lights '
          f'({sum(p["n"] for p in props)} frames)\nwrote {out}')


if __name__ == '__main__':
    main()
