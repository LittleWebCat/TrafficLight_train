#!/usr/bin/env python3
"""Combine several drives' YOLO datasets (each built by build_dataset.py into <dataset>/yolo) into one data.yaml.

Nothing is copied: the data.yaml lists every drive's images/<split> folder that exists, so each drive keeps the
split it was built with (time blocks, or --split for a whole drive). Train with train.py --data <out>.

  python code/combine_datasets.py --out data/combined/all3 \
      data/labels/20261126_102933 data/labels/20261128_160612 data/labels/20261128_160831
"""
import argparse
from pathlib import Path

CLASSES = ['red', 'yellow', 'green', 'other']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('datasets', type=Path, nargs='+', help='dataset folders, each with a yolo/ folder inside')
    parser.add_argument('--out', type=Path, required=True, help='folder for the combined data.yaml')
    args = parser.parse_args()
    splits = {'train': [], 'val': [], 'test': []}
    for d in args.datasets:
        for s in splits:
            img = (d / 'yolo/images' / s).resolve()
            if img.is_dir() and any(img.iterdir()):
                splits[s].append((img, sum(1 for _ in img.iterdir())))
    for s in ('train', 'val'):
        if not splits[s]:
            raise SystemExit(f'no {s} images in any of the datasets')
    args.out.mkdir(parents=True, exist_ok=True)
    lines = []
    for s, dirs in splits.items():
        if dirs:
            lines.append(f'{s}:\n' + ''.join(f'  - {p}\n' for p, _ in dirs))
            print(f'{s}: ' + ', '.join(f'{p.parents[2].name} {n}' for p, n in dirs))
    lines.append('names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(CLASSES)))
    (args.out / 'data.yaml').write_text(''.join(lines))
    print(f'wrote {args.out / "data.yaml"}')


if __name__ == '__main__':
    main()
