#!/usr/bin/env python3
"""Traffic-light labelling, stage 4: final labels and the YOLO-format training set for TLNet.

Manual labels first: a track labelled by hand in label_tool.py (manual_labels.json) takes its states from there as
they are (state 'skip' = frames left out). Lights drawn by hand for what the teachers missed (manual_boxes.json) are
added, interpolated between their keyframes, and replace any tracked box they overlap. Only tracks without a manual label fall back to the VLM, as follows.
Per track (stage 2, tracks.json) a smoother over its frames decides, frame by frame, what the light is, using the VLM
answers of stage 3 (vlm.jsonl, a query every few frames) as the main evidence: 7 states, red / yellow / green / unlit
(a vehicle signal facing the car) and back_or_side / pedestrian / not_light. Between queried frames the state holds
unless the evidence changes; the lamp-hue evidence of stage 2 adds a weak vote to the facing colours (weak because
yellow-painted housings look like lit amber lamps on this camera). Final class per frame:
  red / yellow / green -> 0 / 1 / 2; unlit, back_or_side, pedestrian -> 3 'other'; not_light -> no box (background).
A stretch of a track whose VLM answers are not confident (mean probability of the chosen state < --min-conf over the
queries inside it), or that has no query at all, is 'uncertain': its frames are left out of the training set.
Images: the top --roi-rows of each frame (the network's input strip), boxes clipped to it. Frames with no light are
added as negatives (--neg-ratio of the positives). Split by time in --chunk-s blocks: 80 % train, 10 % val, 10 % test,
so neighbouring frames never land on both sides; --split puts the whole drive in one split instead (a short drive
added to training, or a whole drive kept for testing; combine drives with code/combine_datasets.py). Writes <dataset>/yolo/{images,labels}/{train,val,test}, data.yaml,
labels_final.jsonl (every frame with its final labels) and label_report.json.

  python code/build_dataset.py --dataset data/labels/20261126_102933 --recording data/recording_20261126_102933
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil

import cv2
import numpy as np

CLASSES = ['red', 'yellow', 'green', 'other']
STATES = ['red', 'yellow', 'green', 'unlit', 'back_or_side', 'pedestrian', 'not_light']  # the VLM's answers
CLASS_OF = {'red': 'red', 'yellow': 'yellow', 'green': 'green', 'unlit': 'other', 'back_or_side': 'other', 'pedestrian': 'other'}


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


def viterbi(em, switch):
    """Most likely state sequence with a constant log penalty per change of state."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--roi-rows', type=int, default=448)
    parser.add_argument('--min-conf', type=float, default=0.6, help='mean VLM probability a stretch needs to be kept')
    parser.add_argument('--switch', type=float, default=3.0, help='log penalty for a change of state between frames')
    parser.add_argument('--lamp-weight', type=float, default=0.3, help='weight of the stage-2 lamp-hue vote')
    parser.add_argument('--neg-ratio', type=float, default=0.25)
    parser.add_argument('--chunk-s', type=float, default=20.0)
    parser.add_argument('--split', choices=('train', 'val', 'test'), help='put every frame of this drive in one split')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--labels', type=Path, help='manual labels (default: <dataset>/manual_labels.json, if it exists)')
    parser.add_argument('--labelled-only', action='store_true',
                        help='use only the start of the drive where every track is labelled by hand (labelling in progress)')
    args = parser.parse_args()
    data = json.loads((args.dataset / 'tracks.json').read_text())
    vlm = defaultdict(list)
    if (args.dataset / 'vlm.jsonl').exists():
        for q in read_jsonl(args.dataset / 'vlm.jsonl'):
            vlm[q['track']].append(q)
    labels_path = args.labels or args.dataset / 'manual_labels.json'
    manual = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    teacher = {r['file']: r for r in read_jsonl(args.dataset / 'teacher_boxes.jsonl')}
    report = Counter()
    decisions = []
    per_frame = defaultdict(list)  # file -> [(box, class)] ; None class = leave the frame out
    for t in data['tracks']:
        lab = manual.get(str(t['track']))
        if lab and (lab.get('first'), lab.get('n')) != (t['frames'][0], len(t['frames'])):
            report['manual_labels_stale'] += 1  # tracks.json was rebuilt after labelling: this label is for another track
            lab = None
        if lab:
            report['tracks_manual'] += 1
            for s in lab['segments']:
                state = s['state']
                cls = None if state == 'skip' else 'drop' if state == 'not_light' else CLASS_OF[state]
                reason = 'manual_' + state
                report[f'stretches_{reason}'] += 1
                report[f'frames_{reason}'] += s['to'] - s['from'] + 1
                decisions.append({'track': t['track'], 'from': s['from'], 'to': s['to'], 'state': state, 'source': 'manual',
                                  'label': cls})
                for i in range(s['from'], s['to'] + 1):
                    if cls != 'drop':
                        per_frame[t['frames'][i]].append((t['boxes'][i], cls))
            continue
        qs = {q['i']: q for q in vlm.get(t['track'], [])}
        if not qs:
            report['tracks_unlabelled'] += 1  # no manual label and no VLM answer: its frames are left out
            for f, box in zip(t['frames'], t['boxes']):
                per_frame[f].append((box, None))
            continue
        n = len(t['boxes'])
        em = np.zeros((n, len(STATES)))
        for i in range(n):
            if i in qs:
                p = np.array([qs[i]['probs'][k] for k in STATES])
                em[i] += np.log(0.01 + p)
            ev = t['evidence'][i]
            if ev:  # weak lamp vote among the facing colours
                lam = {'red': 0.25, 'yellow': 0.25, 'green': 0.25, 'unlit': 0.25}
                c = ev.get('colour')
                if c:
                    lam = {k: (0.55 if k == c else 0.15) for k in lam}
                for k, v in lam.items():
                    em[i, STATES.index(k)] += args.lamp_weight * np.log(v)
        path = viterbi(em, args.switch)
        start = 0
        for j in range(1, n + 1):
            if j < n and path[j] == path[start]:
                continue
            state = STATES[path[start]]
            inside = [qs[i]['probs'][state] for i in range(start, j) if i in qs]
            conf = float(np.mean(inside)) if inside else 0.0
            if not inside or conf < args.min_conf:
                cls, reason = None, 'uncertain'
            elif state == 'not_light':
                cls, reason = 'drop', 'not_light'
            else:
                cls, reason = CLASS_OF[state], state
            report[f'stretches_{reason}'] += 1
            report[f'frames_{reason}'] += j - start
            decisions.append({'track': t['track'], 'from': start, 'to': j - 1, 'state': state, 'queries': len(inside),
                              'conf': round(conf, 3), 'label': cls})
            for i in range(start, j):
                if cls != 'drop':
                    per_frame[t['frames'][i]].append((t['boxes'][i], cls))
            start = j
    # lights drawn by hand (label_tool.py, missed-lights mode): keyframes, boxes interpolated between them, each
    # keyframe's state holding until the next one. A drawn box replaces any tracked box it overlaps on that frame.
    files = data['frames']
    k_of = {f: k for k, f in enumerate(files)}
    boxes_path = args.dataset / 'manual_boxes.json'
    drawn = json.loads(boxes_path.read_text())['tracks'] if boxes_path.exists() else []
    drawn_per_frame = defaultdict(list)
    for mt in drawn:
        keys = sorted(((k_of[x['file']], x) for x in mt['keys'] if x['file'] in k_of), key=lambda kx: kx[0])
        report['drawn_lights'] += 1 if keys else 0
        for j, (ka, a) in enumerate(keys):
            kb, b = keys[j + 1] if j + 1 < len(keys) else (ka + 1, a)
            for k in range(ka, kb):
                u = (k - ka) / (kb - ka)
                drawn_per_frame[files[k]].append(([p + (q - p) * u for p, q in zip(a['box'], b['box'])], a['state']))
    for f, items in drawn_per_frame.items():
        before = len(per_frame.get(f, []))
        kept = [(box, c) for box, c in per_frame.get(f, []) if all(iou(box, d) < 0.3 for d, _ in items)]
        report['tracked_boxes_replaced_by_drawn'] += before - len(kept)
        for box, state in items:
            report[f'frames_drawn_{state}'] += 1
            if state != 'not_light':
                kept.append((box, None if state == 'skip' else CLASS_OF[state]))
        per_frame[f] = kept
    # frames: positives, negatives, left out
    use = files
    if args.labelled_only:  # stop at the first track (in drive order) without a manual label
        cut = next((t['fi'][0] for t in sorted(data['tracks'], key=lambda t: t['fi'][0])
                    if str(t['track']) not in manual or manual[str(t['track'])].get('first') != t['frames'][0]), len(files))
        use = files[:cut]
        print(f'--labelled-only: frames 0..{cut - 1} of {len(files)} (up to {files[min(cut, len(files) - 1)]})')
    stamps = {f: teacher[f]['stamp_ns'] for f in files}
    t0 = min(stamps.values())
    pos = [f for f in use if per_frame.get(f) and all(c is not None for _, c in per_frame[f])]
    dropped = [f for f in use if per_frame.get(f) and any(c is None for _, c in per_frame[f])]
    # negatives: no kept light and no confident teacher box at all (unlabelled lights must not become background)
    negs = [f for f in use if not per_frame.get(f) and not any(max(b['conf'].values()) >= 0.3 for b in teacher[f]['boxes'])]
    random.Random(args.seed).shuffle(negs)
    negs = negs[:int(args.neg_ratio * len(pos))]
    out = args.dataset / 'yolo'
    if out.exists():  # rebuilt from scratch: a frame left from an earlier split would leak between train and test
        shutil.rmtree(out)
    out.mkdir(parents=True)
    split_of = lambda f: ('test' if int((stamps[f] - t0) / 1e9 / args.chunk_s) % 10 == 4 else
                          'val' if int((stamps[f] - t0) / 1e9 / args.chunk_s) % 10 == 9 else 'train')
    if args.split:
        split_of = lambda f: args.split
    counts = Counter()
    final = (args.dataset / 'labels_final.jsonl').open('w')
    for f in sorted(pos + negs, key=lambda f: stamps[f]):
        split = split_of(f)
        img = cv2.imread(str(args.recording / f))
        roi = img[:args.roi_rows]
        H, W = roi.shape[:2]
        lines = []
        for box, c in per_frame.get(f, []):
            x0, y0, x1, y1 = box
            y1c = min(y1, H)
            if y1c - y0 < 0.6 * (y1 - y0):  # mostly below the strip
                continue
            x0, x1 = max(x0, 0), min(x1, W)
            lines.append(f'{CLASSES.index(c)} {(x0 + x1) / 2 / W:.6f} {(y0 + y1c) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1c - y0) / H:.6f}')
            counts[(split, c)] += 1
        stem = Path(f).stem
        (out / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out / 'labels' / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / 'images' / split / f'{stem}.jpg'), roi, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / 'labels' / split / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
        counts[(split, 'images')] += 1
        final.write(json.dumps({'file': f, 'split': split, 'labels': [[round(v, 1) for v in b] + [c] for b, c in per_frame.get(f, [])]}) + '\n')
    final.close()
    (out / 'data.yaml').write_text(f'path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n'
                                   f'names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    rep = {'frames_total': len(use), 'frames_positive': len(pos), 'frames_left_out': len(dropped), 'frames_negative': len(negs),
           'decisions': dict(report), 'boxes': {f'{s}/{c}': n for (s, c), n in sorted(counts.items())},
           'stretches': decisions}
    (args.dataset / 'label_report.json').write_text(json.dumps(rep, indent=1) + '\n')
    print(json.dumps({k: v for k, v in rep.items() if k != 'stretches'}, indent=1))


if __name__ == '__main__':
    main()
