#!/usr/bin/env python3
"""Traffic-light labelling, stage 2: tracks over time and per-box colour evidence.

Reads stage 1 (teacher_boxes.jsonl), links boxes frame to frame (constant-velocity box prediction, Hungarian on IoU
with a centre-distance fallback for small fast-moving boxes) and keeps a light only when its track is confirmed:
at least --min-len observations with teacher agreement. Gaps up to --max-gap frames inside a track are filled by
interpolation (lights the teachers missed for a moment). For every kept box it measures the colour evidence:
  * lamp: inside the box, pixels that are bright and saturated (a lit lamp) by hue (warm = red or amber, green), their
    share of the box, and where they sit. This camera shows red lamps orange in sun, so hue only separates warm from
    green; on a vertical head (taller than 1.5x its width) the lit lamp's height decides red (top) from yellow
    (middle); on other heads the hue split is used. 'colour' is the single box's verdict when it is clear;
  * the light-state model's colour vote from stage 1.
Then per track a 4-state smoother (red, yellow, green, dark) picks a colour sequence that only changes when the
evidence does for a while (LED flicker and single misreads are ignored), and splits the track into segments of one
colour. Writes tracks.json (per track: boxes, evidence, smoothed colour, segments) for stage 3.

  python code/tracks_colour.py --dataset data/labels/20261126_102933 --recording data/recording_20261126_102933
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

STATES = ('red', 'yellow', 'green', 'dark')
HUE = {'red': ((0, 9), (165, 180)), 'yellow': ((10, 34),), 'green': ((40, 100),)}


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


def candidate(b):
    """A fused stage-1 box worth tracking: one confident teacher or two agreeing ones."""
    conf = b['conf']
    return max(conf.values()) >= 0.25 or len(conf) >= 2


def lamp_evidence(img, box):
    """Lit-lamp colour shares, position inside the box, and the box's own colour when it is clear."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    crop = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).astype(np.int32)
    h, s, v = crop[..., 0], crop[..., 1], crop[..., 2]
    vmax = max(int(np.percentile(v, 99)), 1)
    lit = (v >= max(0.7 * vmax, 120)) & (s >= 70)
    area = lit.size
    shares, pos = {}, {}
    for name, ranges in HUE.items():
        m = np.zeros_like(lit)
        for a, b in ranges:
            m |= (h >= a) & (h <= b)
        m &= lit
        shares[name] = round(float((v * m).sum()) / (255.0 * area), 4)
        if m.any():
            ys, xs = np.nonzero(m)
            pos[name] = [round(float(xs.mean() / m.shape[1]), 3), round(float(ys.mean() / m.shape[0]), 3)]
    ev = {'shares': shares, 'pos': pos, 'aspect': round((y1 - y0) / max(x1 - x0, 1), 2), 'vmax': vmax}
    ev['split'] = warm_split(ev)
    ev['colour'] = frame_colour(ev)
    return ev


def warm_pos(ev):
    """Height (0 top .. 1 bottom) of the warm lit pixels."""
    pts = [(ev['pos'][k][1], ev['shares'][k]) for k in ('red', 'yellow') if k in ev['pos']]
    w = sum(p[1] for p in pts)
    return sum(p[0] * p[1] for p in pts) / w if w > 0 else None


def warm_split(ev):
    """(p_red, p_yellow) of a warm lamp: by its height on a vertical head, else by hue."""
    sh = ev['shares']
    cy = warm_pos(ev)
    if ev['aspect'] >= 1.5 and cy is not None:
        r, y = np.exp(-((cy - 0.2) / 0.13) ** 2), np.exp(-((cy - 0.5) / 0.13) ** 2)
    else:
        r, y = sh['red'], sh['yellow']
    tot = r + y
    return (0.5, 0.5) if tot <= 0 else (float(r / tot), float(y / tot))


def frame_colour(ev, min_share=0.01):
    """The single box's colour when it is clear (one lit colour dominating), else None."""
    sh = ev['shares']
    warm, green = sh['red'] + sh['yellow'], sh['green']
    if green >= min_share and green >= 3 * warm:
        return 'green'
    if warm >= min_share and warm >= 3 * green:
        pr, py = ev['split']
        return 'red' if pr >= 0.75 else 'yellow' if py >= 0.75 else None
    return None


def emission(ev, state_colour):
    """Log-likelihood of each state given one box's evidence."""
    out = np.zeros(len(STATES))
    if ev is not None:
        sh = ev['shares']
        warm, green = sh['red'] + sh['yellow'], sh['green']
        tot = warm + green
        if tot < 0.004:  # nothing lit and saturated
            out += np.log([0.15, 0.15, 0.15, 0.55])
        else:
            pr, py = ev['split']
            p = np.array([warm * pr, warm * py, green]) / tot
            out += np.log(np.r_[0.05 + 0.9 * p, 0.05])
    if state_colour:  # the old light-state model, when it ran (weaker: it also reads orange as yellow)
        c = max(state_colour, key=state_colour.get)
        conf = state_colour[c]
        vote = np.full(len(STATES), (1 - conf) / 3)
        vote[STATES.index(c)] = conf
        out += 0.4 * np.log(np.maximum(vote, 0.02))
    return out


def smooth(em, switch=4.0):
    """Viterbi over states with a constant switching penalty (log)."""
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
    parser.add_argument('--min-len', type=int, default=4)
    parser.add_argument('--max-gap', type=int, default=4, help='frames (of stage 1) a track may miss')
    args = parser.parse_args()
    frames = sorted(read_jsonl(args.dataset / 'teacher_boxes.jsonl'), key=lambda f: f['index'])
    tracks, active, next_id = {}, [], 0
    for fi, f in enumerate(frames):
        boxes = [b for b in f['boxes'] if candidate(b)]
        preds = []
        for tid in active:
            obs = tracks[tid]['obs']
            last = obs[-1]
            if len(obs) >= 2:
                prev = obs[-2]
                k = (fi - last['fi']) / max(last['fi'] - prev['fi'], 1)
                preds.append([l + (l - p) * k for l, p in zip(last['box'], prev['box'])])
            else:
                preds.append(last['box'])
        cost = np.ones((len(active), len(boxes)))
        for i, pb in enumerate(preds):
            ph = pb[3] - pb[1]
            for j, b in enumerate(boxes):
                o = iou(pb, b['box'])
                d = np.hypot((pb[0] + pb[2] - b['box'][0] - b['box'][2]) / 2, (pb[1] + pb[3] - b['box'][1] - b['box'][3]) / 2)
                if o > 0.2 or d < 0.5 * max(ph, 8):
                    cost[i, j] = 1 - max(o, 0.21)
        used = set()
        if len(active) and len(boxes):
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 0.8:
                    tracks[active[i]]['obs'].append({'fi': fi, **boxes[j]})
                    used.add(j)
        for j, b in enumerate(boxes):
            if j not in used:
                tracks[next_id] = {'obs': [{'fi': fi, **b}]}
                active.append(next_id)
                next_id += 1
        active = [t for t in active if fi - tracks[t]['obs'][-1]['fi'] <= args.max_gap]
    # confirm, fill gaps
    kept = {}
    for tid, t in tracks.items():
        obs = t['obs']
        confs = [max(o['conf'].values()) for o in obs]
        multi = np.mean([len(o['conf']) >= 2 for o in obs])
        if len(obs) >= args.min_len and (np.mean(confs) >= 0.3 or multi >= 0.5) or (len(obs) >= 2 and max(confs) >= 0.6 and multi == 1.0):
            full = []
            for a, b in zip(obs, obs[1:] + [None]):
                full.append({**a, 'interp': False})
                if b is not None:
                    for g in range(a['fi'] + 1, b['fi']):
                        u = (g - a['fi']) / (b['fi'] - a['fi'])
                        full.append({'fi': g, 'box': [round(p + (q - p) * u, 1) for p, q in zip(a['box'], b['box'])],
                                     'conf': {}, 'state_colour': None, 'interp': True})
            kept[tid] = full
    print(f'{len(frames)} frames, {len(tracks)} raw tracks, {len(kept)} confirmed, '
          f'{sum(len(v) for v in kept.values())} boxes ({sum(o["interp"] for v in kept.values() for o in v)} interpolated)')
    # colour evidence
    by_frame = {}
    for tid, obs in kept.items():
        for o in obs:
            by_frame.setdefault(o['fi'], []).append(o)
    for fi, obs in by_frame.items():
        img = cv2.imread(str(args.recording / frames[fi]['file']))
        for o in obs:
            o['ev'] = lamp_evidence(img, o['box'])
    out = []
    for tid, obs in kept.items():
        em = np.array([emission(o['ev'], o['state_colour']) for o in obs])
        path = smooth(em)
        segs, start = [], 0
        for i in range(1, len(path) + 1):
            if i == len(path) or path[i] != path[start]:
                segs.append({'from': start, 'to': i - 1, 'colour': STATES[path[start]]})
                start = i
        out.append({'track': tid, 'frames': [frames[o['fi']]['file'] for o in obs], 'fi': [o['fi'] for o in obs],
                    'boxes': [o['box'] for o in obs], 'interp': [o['interp'] for o in obs],
                    'teacher_conf': [round(max(o['conf'].values()), 3) if o['conf'] else None for o in obs],
                    'state_colour': [o['state_colour'] for o in obs], 'evidence': [o['ev'] for o in obs],
                    'colour': [STATES[p] for p in path], 'segments': segs})
    (args.dataset / 'tracks.json').write_text(json.dumps({'frames': [f['file'] for f in frames], 'tracks': out}))
    from collections import Counter
    c = Counter(s['colour'] for t in out for s in t['segments'])
    print('segments by smoothed colour:', dict(c), '| boxes by colour:', dict(Counter(x for t in out for x in t['colour'])))
    print(f'wrote {args.dataset / "tracks.json"}')


if __name__ == '__main__':
    main()
