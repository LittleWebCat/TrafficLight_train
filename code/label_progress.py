#!/usr/bin/env python3
"""Labelling progress: which tracks are labelled by hand (label_tool.py) and which are not.

Writes <dataset>/unlabelled_tracks.csv (one row per track still to label, in drive order, with the stage-2 guess) and
<dataset>/label_progress.json (counts by state, the labelled stretch of the drive and where to resume). Run it any time;
it only reads the label files.

  python code/label_progress.py --dataset data/labels/20261126_102933
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

FPS = 30.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.dataset / 'tracks.json').read_text())
    lp = args.dataset / 'manual_labels.json'
    labels = json.loads(lp.read_text()) if lp.exists() else {}
    bp = args.dataset / 'manual_boxes.json'
    drawn = json.loads(bp.read_text())['tracks'] if bp.exists() else []
    tracks = sorted(data['tracks'], key=lambda t: t['fi'][0])
    sec = lambda f: round(int(Path(f).stem) / FPS, 1)
    done, todo = [], []
    for t in tracks:
        lab = labels.get(str(t['track']))
        ok = lab and lab.get('first') == t['frames'][0] and lab.get('n') == len(t['frames'])
        (done if ok else todo).append(t)
    rows = [{'track': t['track'], 'start_s': sec(t['frames'][0]), 'end_s': sec(t['frames'][-1]), 'first_frame': t['frames'][0],
             'last_frame': t['frames'][-1], 'n_frames': len(t['frames']),
             'stage2_guess': '/'.join(dict.fromkeys(s['colour'] for s in t['segments']))} for t in todo]
    with (args.dataset / 'unlabelled_tracks.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['track'])
        w.writeheader()
        w.writerows(rows)
    frames, segs = Counter(), Counter()
    for t in done:
        for s in labels[str(t['track'])]['segments']:
            segs[s['state']] += 1
            frames[s['state']] += s['to'] - s['from'] + 1
    # the drive is fully labelled up to the first unlabelled track (every track starting before it is labelled)
    cut = todo[0]['fi'][0] if todo else len(data['frames'])
    prog = {'tracks_total': len(tracks), 'tracks_labelled': len(done), 'tracks_unlabelled': len(todo),
            'fully_labelled_until': {'stage1_frame_index': cut, 'file': data['frames'][cut] if cut < len(data['frames']) else None,
                                     'drive_time_s': sec(data['frames'][min(cut, len(data['frames']) - 1)])},
            'resume_at_track': todo[0]['track'] if todo else None,
            'unlabelled_inside_labelled_stretch': [t['track'] for t in todo if t['fi'][0] < (done[-1]['fi'][0] if done else 0)],
            'segments_by_state': dict(segs), 'frames_by_state': dict(frames),
            'drawn_lights': len(drawn), 'drawn_keyframes': sum(len(t['keys']) for t in drawn)}
    (args.dataset / 'label_progress.json').write_text(json.dumps(prog, indent=1) + '\n')
    print(json.dumps(prog, indent=1))
    print(f'wrote {args.dataset / "unlabelled_tracks.csv"} ({len(rows)} tracks) and {args.dataset / "label_progress.json"}')


if __name__ == '__main__':
    main()
