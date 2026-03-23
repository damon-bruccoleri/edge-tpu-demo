#!/usr/bin/env bash
# Remote verification: CSI camera (rpicam) + Coral USB Edge TPU (PyCoral in Python 3.9 venv).
#
# Run on the Pi from your workstation (hostname RoWPI):
#   ssh admin@RoWPI 'bash ~/edge-tpu-demo/run_remote_verify.sh'
#
# Fetch the captured JPEG:
#   scp admin@RoWPI:~/edge-tpu-demo/demo_out/camera_verify.jpg .
#
# Venv: Python 3.9.18 from ~/.pyenv/versions/3.9.18; packages installed with:
#   pip install --extra-index-url https://google-coral.github.io/py-repo/ \
#     "tflite-runtime>=2.5,<2.6" "pycoral~=2.0"
#   pip install 'numpy>=1.23,<2' --force-reinstall
# Pins used here: tflite-runtime==2.5.0.post1, pycoral==2.0.0, numpy==1.26.4 (numpy 2.x breaks pycoral wheels).
#
# If Coral reports USB/permission errors: confirm user is in group plugdev, then unplug/replug the accelerator.

set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$DEMO_DIR/demo_out"
mkdir -p "$OUT_DIR"

echo "======== CAMERA ========"
cam_out="$(rpicam-hello --list-cameras 2>&1)" || true
echo "$cam_out"
if echo "$cam_out" | grep -q "No cameras available"; then
  echo "ERROR: No camera detected."
  exit 1
fi

echo
echo "Capturing still -> ${OUT_DIR}/camera_verify.jpg"
rpicam-still -o "${OUT_DIR}/camera_verify.jpg" --timeout 8000 --nopreview

if [[ ! -s "${OUT_DIR}/camera_verify.jpg" ]]; then
  echo "ERROR: Camera capture failed (missing or empty JPEG)."
  exit 1
fi

echo "OK. Fetch with: scp admin@RoWPI:~/edge-tpu-demo/demo_out/camera_verify.jpg ."

echo
echo "======== CORAL (Edge TPU) ========"
exec "${DEMO_DIR}/.venv/bin/python" "${DEMO_DIR}/coral_classify.py" \
  -m "${DEMO_DIR}/test_data/mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite" \
  -l "${DEMO_DIR}/test_data/inat_bird_labels.txt" \
  -i "${DEMO_DIR}/test_data/parrot.jpg" \
  -c 5
