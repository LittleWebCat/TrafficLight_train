#!/usr/bin/env python3
"""Export a trained TLNet to ONNX for the car: fixed input 1 x 3 x 448 x 1024 (the top strip of the 1024 x 768 narrow
image, RGB, 0-1), outputs the raw detection tensor (boxes + 4 class scores, NMS done by the caller).

ONNX is portable; the TensorRT engine must be built ON THE THOR (engines only run on the GPU they were built for):
  /usr/src/tensorrt/bin/trtexec --onnx=tlnet_n.onnx --fp16 --saveEngine=tlnet_n_fp16.engine --memPoolSize=workspace:256

  python code/export_onnx.py [--weights results/tlnet_n/weights/best.pt]   # -> results/tlnet_n.onnx
"""
import argparse
from pathlib import Path
import shutil

BUNDLE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', type=Path, default=BUNDLE / 'results/tlnet_n/weights/best.pt')
    parser.add_argument('--height', type=int, default=448)
    parser.add_argument('--width', type=int, default=1024)
    args = parser.parse_args()
    import importlib.util
    from ultralytics import YOLO
    simplify = importlib.util.find_spec('onnxslim') is not None  # optional clean-up; TensorRT does not need it
    path = YOLO(str(args.weights)).export(format='onnx', imgsz=[args.height, args.width], opset=17, simplify=simplify,
                                          dynamic=False, batch=1, half=False)
    run = args.weights.parent.parent.name
    out = BUNDLE / 'results' / f'{run}.onnx'
    shutil.copy(path, out)
    print(f'wrote {out}\non the Thor: /usr/src/tensorrt/bin/trtexec --onnx={out.name} --fp16 '
          f'--saveEngine={run}_fp16.engine --memPoolSize=workspace:256')


if __name__ == '__main__':
    main()
