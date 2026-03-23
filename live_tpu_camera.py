#!/usr/bin/env python3
# Copyright 2019 Google LLC (detect pipeline); live loop additions for local demo.
# SPDX-License-Identifier: Apache-2.0
"""Live CSI/USB camera view with Coral Edge TPU COCO object detection.

Requires: ~/edge-tpu-demo/.venv (Python 3.9, PyCoral, tflite-runtime, numpy<2). Use opencv-python
4.9.x (not 4.13+): newer OpenCV wheels require numpy 2.x which breaks PyCoral's extension module.

Press q or Esc to quit. If the preview window fails on Wayland, try running from a desktop
session with XWayland, or set QT_QPA_PLATFORM in run_live_demo.sh.

Camera index: pass --camera N or set env TPU_DEMO_CAMERA (default 0).
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

import cv2
from PIL import Image

from pycoral.adapters import common
from pycoral.adapters import detect
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter


def main() -> None:
    demo_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(
        demo_dir, 'test_data', 'ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite')
    default_labels = os.path.join(demo_dir, 'test_data', 'coco_labels.txt')

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-m', '--model', default=default_model, help='Edge TPU .tflite model')
    parser.add_argument('-l', '--labels', default=default_labels, help='Labels text file')
    parser.add_argument(
        '-c', '--camera', type=int,
        default=int(os.environ.get('TPU_DEMO_CAMERA', '0')),
        help='OpenCV camera index (or env TPU_DEMO_CAMERA)')
    parser.add_argument('-t', '--threshold', type=float, default=0.4,
                        help='Detection score threshold')
    parser.add_argument(
        '--stride', type=int, default=2,
        help='Run TPU inference every N frames (higher = smoother preview, slower labels)')
    args = parser.parse_args()

    labels = read_label_file(args.labels)
    interpreter = make_interpreter(args.model)
    interpreter.allocate_tensors()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print('ERROR: Cannot open camera index', args.camera, file=sys.stderr)
        sys.exit(1)

    window = 'Coral TPU + Camera (q to quit)'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    last_objs: list = []
    frame_times: collections.deque = collections.deque(maxlen=30)
    frame_i = 0

    while True:
        t_loop = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            print('ERROR: Frame grab failed', file=sys.stderr)
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        if frame_i % args.stride == 0:
            _, scale = common.set_resized_input(
                interpreter, pil_image.size,
                lambda size: pil_image.resize(size, Image.LANCZOS))
            interpreter.invoke()
            last_objs = detect.get_objects(interpreter, args.threshold, scale)

        for obj in last_objs:
            bbox = obj.bbox
            x0, y0, x1, y1 = int(bbox.xmin), int(bbox.ymin), int(bbox.xmax), int(bbox.ymax)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 255), 2)
            text = '%s %.2f' % (labels.get(obj.id, obj.id), obj.score)
            cv2.putText(
                frame, text, (x0, max(22, y0 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

        frame_times.append(time.perf_counter() - t_loop)
        avg = sum(frame_times) / len(frame_times)
        fps = 1.0 / avg if avg > 0 else 0.0
        cv2.putText(
            frame, 'FPS: %.1f  |  infer every %d frame(s)' % (fps, args.stride),
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow(window, frame)
        frame_i += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
