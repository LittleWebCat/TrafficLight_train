#!/usr/bin/env python3
"""Contact sheets to check labels by eye: crops of lights grouped by their label, one image per label.

  python code/review_sheet.py --source tracks --dataset data/labels/<rec> --recording data/recording_<rec>   # stage 2 colours
  python code/review_sheet.py --source vlm    --dataset ... --recording ...   # stage 3 answers (vlm.jsonl)
  python code/review_sheet.py --source final  --dataset ... --recording ...   # stage 4 final labels
  python code/review_sheet.py --source vlm --vlm-file data/labels/vlm_check/vlm.jsonl ...   # the step 3a check
Writes <dataset>/review/<source>_<label>.jpg (up to --per-label crops each, spread over the drive).
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import cv2
import numpy as np


def read_jsonl(path):
    out = []
    for line in Path(path).open():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def crop(img, box, px=160):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(1.5 * max(x1 - x0, y1 - y0), 30)
    X0, Y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    X1, Y1 = int(min(cx + half, img.shape[1])), int(min(cy + half, img.shape[0]))
    c = img[Y0:Y1, X0:X1].copy()
    s = px / max(c.shape[:2])
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(c, (int((x0 - X0) * s) - 2, int((y0 - Y0) * s) - 2), (int((x1 - X0) * s) + 2, int((y1 - Y0) * s) + 2), (255, 0, 255), 1)
    return cv2.copyMakeBorder(c, 0, px - c.shape[0], 0, px - c.shape[1], cv2.BORDER_CONSTANT)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', choices=('tracks', 'vlm', 'final'), required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--vlm-file', type=Path, help='default: <dataset>/vlm.jsonl')
    parser.add_argument('--per-label', type=int, default=48)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    items = defaultdict(list)  # label -> [(frame, box, caption)]
    if args.source == 'tracks':
        data = json.loads((args.dataset / 'tracks.json').read_text())
        for t in data['tracks']:
            for seg in t['segments']:
                i = (seg['from'] + seg['to']) // 2
                items[seg['colour']].append((t['frames'][i], t['boxes'][i], f"t{t['track']} n{seg['to'] - seg['from'] + 1}"))
    elif args.source == 'vlm':
        for q in read_jsonl(args.vlm_file or args.dataset / 'vlm.jsonl'):
            top = max(q['probs'], key=q['probs'].get)
            items[top].append((q['frame'], q['box'], f"t{q['track']} {q['probs'][top]:.2f}"))
    else:
        for r in read_jsonl(args.dataset / 'labels_final.jsonl'):
            for *box, c in r['labels']:
                items[str(c)].append((r['file'], box, r['split']))
    out = args.dataset / 'review'
    out.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    for label, rows in sorted(items.items()):
        rows = sorted(rows, key=lambda r: r[0])
        if len(rows) > args.per_label:
            rows = sorted(rng.sample(rows, args.per_label), key=lambda r: r[0])
        tiles = []
        for frame, box, cap in rows:
            t = crop(cv2.imread(str(args.recording / frame)), box)
            lab = np.zeros((22, t.shape[1], 3), np.uint8)
            cv2.putText(lab, cap[:24], (3, 15), 0, 0.45, (255, 255, 255), 1)
            tiles.append(np.vstack([t, lab]))
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        path = out / f'{args.source}_{label}.jpg'
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f'{label}: {len(items[label])} items -> {path}')


if __name__ == '__main__':
    main()
