#!/usr/bin/env python3
"""Traffic-light labelling, stage 3: a vision-language model (Qwen3-VL-8B) judges what each tracked light is.

For every track from stage 2 (tracks.json) frames are sampled all along the track: one per --every frames (the most
teacher-confident in each window, at least one per track), so stage 4 can follow colour changes with the VLM itself
(the lamp-hue evidence of stage 2 is unreliable on this camera: yellow-painted housings look like lit amber lamps). Each query shows the light with context (3x its box, outlined in
magenta, upscaled to --crop-px) and asks for one letter:
  A red / B yellow / C green: a vehicle signal facing the camera with that lamp lit,
  D unlit: a vehicle signal facing the camera, no lamp clearly lit,
  E back or side of a signal, F pedestrian signal, G not a traffic light.
The answer is read as probabilities over the seven letters (the next-token distribution), not a single word.
Red lamps look orange and green lamps white-cyan on this camera in sun, so the question tells the model to decide by
which lamp is lit (top red, middle yellow, bottom green) and to judge only the object inside the rectangle; check it
first on a sample (vlm_sample.py + review_sheet.py, README step 3a). Writes vlm.jsonl (one line per query; resumes).

  python code/vlm_colour.py --dataset data/labels/20261126_102933 --recording data/recording_20261126_102933
  python code/vlm_colour.py ... --sample 48 --out data/labels/20261126_102933/vlm_check.jsonl   # quick check first
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from PIL import Image

BUNDLE = Path(__file__).resolve().parents[1]
LOCAL_MODEL = BUNDLE / 'models/Qwen3-VL-8B-Instruct'

LETTERS = 'ABCDEFG'
NAMES = ['red', 'yellow', 'green', 'unlit', 'back_or_side', 'pedestrian', 'not_light']
PROMPT = ('Look only at the object inside the magenta rectangle. It is from a car camera in bright sun, so colours are '
          'washed out: red lamps can look orange, green lamps can look white or pale cyan. Decide the colour by WHICH lamp '
          'is lit: in a vertical signal red is the top lamp, yellow the middle one, green the bottom one (or a green arrow).\n'
          'Answer with one letter.\n'
          'A: a vehicle traffic signal facing the camera, its red (top) lamp lit\n'
          'B: a vehicle traffic signal facing the camera, its yellow (middle) lamp lit\n'
          'C: a vehicle traffic signal facing the camera, its green (bottom) lamp or a green arrow lit\n'
          'D: a vehicle traffic signal facing the camera, no lamp lit or the lit lamp cannot be seen\n'
          'E: the back or the side of a traffic signal (its lamps are not visible)\n'
          'F: a pedestrian crossing signal (walking person or hand)\n'
          'G: anything else inside the rectangle (a sign, a pole, a building, a vehicle)')


def read_jsonl(path):
    """Records of a JSON-lines file; a line cut off by a crash or power loss is skipped."""
    out = []
    for line in Path(path).open():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def crop_query(img, box, out_px):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(1.5 * max(w, h), 40)
    X0, Y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    X1, Y1 = int(min(cx + half, img.shape[1])), int(min(cy + half, img.shape[0]))
    crop = img[Y0:Y1, X0:X1].copy()
    s = out_px / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    m = 3  # outline just outside the box so the lamps stay visible
    cv2.rectangle(crop, (int((x0 - X0) * s) - m, int((y0 - Y0) * s) - m), (int((x1 - X0) * s) + m, int((y1 - Y0) * s) + m),
                  (255, 0, 255), 2)
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def pick(track, every):
    """Query indices along the track: the most teacher-confident non-interpolated frame in each window of `every`."""
    idx = [i for i in range(len(track['boxes'])) if not track['interp'][i]]
    if not idx:
        return []
    conf = np.array([track['teacher_conf'][i] or 0 for i in idx])
    windows = np.array_split(np.arange(len(idx)), max(1, round(len(idx) / every)))
    return [idx[w[int(np.argmax(conf[w]))]] for w in windows if len(w)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--model', default=str(LOCAL_MODEL) if LOCAL_MODEL.exists() else 'Qwen/Qwen3-VL-8B-Instruct')
    parser.add_argument('--every', type=int, default=6, help='one query per this many frames of a track (stage-1 frames)')
    parser.add_argument('--crop-px', type=int, default=384)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--sample', type=int, help='only n queries spread over the whole drive (the step 3a check)')
    parser.add_argument('--out', type=Path, help='default: <dataset>/vlm.jsonl')
    args = parser.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    data = json.loads((args.dataset / 'tracks.json').read_text())
    queries = [(t['track'], i, None, t['frames'][i], t['boxes'][i]) for t in data['tracks'] for i in pick(t, args.every)]
    if args.sample:  # one per track, tracks spread over the drive
        firsts = list({q[0]: q for q in queries}.values())
        queries = [firsts[int(k)] for k in np.linspace(0, len(firsts) - 1, min(args.sample, len(firsts)))]
    out_path = args.out or args.dataset / 'vlm.jsonl'
    done = set()
    if out_path.exists():
        done = {(q['track'], q['i']) for q in read_jsonl(out_path)}
    queries = [q for q in queries if (q[0], q[1]) not in done]
    print(f'{len(data["tracks"])} tracks, {len(queries)} queries to run ({len(done)} done)', flush=True)
    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = 'left'
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map='cuda').eval()
    letter_ids = [processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    t0 = time.time()
    with out_path.open('a') as f:
        for b in range(0, len(queries), args.batch):
            batch = queries[b:b + args.batch]
            images, texts = [], []
            for tid, i, si, frame, box in batch:
                img = cv2.imread(str(args.recording / frame))
                images.append(crop_query(img, box, args.crop_px))
                msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            inputs = processor(text=texts, images=images, return_tensors='pt', padding=True).to('cuda')
            with torch.no_grad():
                logits = model(**inputs).logits[:, -1, :]
            probs = torch.softmax(logits[:, letter_ids].float(), dim=-1).cpu().numpy()
            for (tid, i, si, frame, box), p in zip(batch, probs):
                f.write(json.dumps({'track': tid, 'i': i, 'frame': frame, 'box': box,
                                    'probs': {n: round(float(v), 4) for n, v in zip(NAMES, p)}}) + '\n')
            f.flush()
            n = b + len(batch)
            if n % (args.batch * 25) == 0 or n == len(queries):
                rate = n / (time.time() - t0)
                print(f'{n}/{len(queries)} queries, {rate:.1f}/s, {(len(queries) - n) / rate / 60:.0f} min left', flush=True)
    print(f'wrote {out_path}')


if __name__ == '__main__':
    main()
