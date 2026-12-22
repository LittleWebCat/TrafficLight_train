#!/usr/bin/env python3
"""Train TLNet (code/tlnet.yaml) on the labelled dataset, then score it on the held-out test split.

The network config is written per run with only the chosen width (n or s) so the toolkit builds that one; layers
0-6 start from YOLO11n's COCO weights (models/yolo11n.pt). Augmentation keeps colours: hue shift is OFF (it would turn
red into yellow or green), saturation / brightness are varied moderately (sun, shade, exposure); mosaic and scale
(0.6-1.4x) vary light size and position; horizontal flip is on (vertical heads keep red on top). Writes
results/<name>/ (weights/best.pt, training curves) and results/<name>/test_metrics.json.

  python code/train.py [--scale n] [--epochs 150] [--batch 32] [--name tlnet_n]
"""
import argparse
import json
from pathlib import Path

import yaml

BUNDLE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=BUNDLE / 'data/labels/20261126_102933/yolo/data.yaml')
    parser.add_argument('--scale', choices=('n', 's'), default='n', help='n: 0.79 M parameters; s: twice the width')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--imgsz', type=int, default=1024, help='training size (the 1024 x 448 strips are letterboxed)')
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--cache', default='ram', help="'ram', 'disk' or 'false'")
    parser.add_argument('--pretrained', type=Path, default=BUNDLE / 'models/yolo11n.pt')
    parser.add_argument('--name', help='default: tlnet_<scale>')
    parser.add_argument('--resume', action='store_true', help='continue results/<name>/weights/last.pt after a stop')
    args = parser.parse_args()
    import numpy as np
    if not hasattr(np, 'trapz'):  # NumPy >= 2.4 removed it; older Ultralytics metrics still call it
        np.trapz = np.trapezoid
    from ultralytics import YOLO
    name = args.name or f'tlnet_{args.scale}'
    out = BUNDLE / 'results' / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((BUNDLE / 'code/tlnet.yaml').read_text())
    cfg['scales'] = {args.scale: cfg['scales'][args.scale]}
    cfg_path = out / f'tlnet_{args.scale}.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    last = out / 'weights/last.pt'
    if args.resume:  # carry on an interrupted run with its own saved settings
        if not last.exists():
            raise SystemExit(f'nothing to resume: {last} does not exist')
        YOLO(str(last)).train(resume=True)
    else:
        train_new(args, YOLO, cfg_path, name)
    evaluate(args, YOLO, out, name)


def train_new(args, YOLO, cfg_path, name):
    model = YOLO(str(cfg_path))
    if args.pretrained.exists():
        model.load(str(args.pretrained))  # copies the layers whose shapes match (0-6)
    cache = False if args.cache == 'false' else args.cache
    model.train(data=str(args.data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.device,
                workers=args.workers, cache=cache, project=str(BUNDLE / 'results'), name=name, exist_ok=True,
                hsv_h=0.0, hsv_s=0.4, hsv_v=0.35, fliplr=0.5, flipud=0.0, degrees=0.0, translate=0.1, scale=0.4,
                mosaic=1.0, mixup=0.0, close_mosaic=15, cos_lr=True, patience=40, seed=0, plots=True)


def evaluate(args, YOLO, out, name):
    best = out / 'weights/best.pt'
    m = YOLO(str(best))
    metrics = m.val(data=str(args.data), split='test', imgsz=args.imgsz, rect=True, batch=16, device=args.device,
                    project=str(BUNDLE / 'results'), name=f'{name}_test', exist_ok=True)
    names = m.names
    report = {'weights': str(best), 'scale': args.scale, 'test': {
        'mAP50': round(float(metrics.box.map50), 4), 'mAP50-95': round(float(metrics.box.map), 4),
        'precision': round(float(metrics.box.mp), 4), 'recall': round(float(metrics.box.mr), 4),
        'per_class_mAP50': {names[int(c)]: round(float(v), 4) for c, v in zip(metrics.box.ap_class_index, metrics.box.ap50)}}}
    (out / 'test_metrics.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
