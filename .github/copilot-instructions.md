Purpose

This repository contains small Coral Edge TPU demos for Raspberry Pi / Linux: a live OpenCV camera preview with COCO detection (live_tpu_camera.py), a single-image classifier (coral_classify.py), and helper scripts for remote/CI-style verification (run_remote_verify.sh). The test_data/ directory holds example .tflite models, labels, and images used by the demos.

Build, test, and lint commands

- No build/test/lint configuration or CI detected in this repo.
- To run the live demo (uses the bundled venv):
  ./run_live_demo.sh [--model MODEL] [--labels LABELS] [--camera N] [--threshold X] [--stride N]
- To run the remote verification script (captures a still then classifies):
  ./run_remote_verify.sh
- To classify a single image directly (example):
  ./.venv/bin/python coral_classify.py \
    -m test_data/mobilenet_v2_1.0_224_inat_bird_quant_edgetpu.tflite \
    -l test_data/inat_bird_labels.txt \
    -i test_data/parrot.jpg
- Virtualenv / requirements (notes from scripts):
  * Python: 3.9 recommended (project expects pycoral wheels built against Python 3.9)
  * Install with the extra index for Coral packages (example from run_remote_verify.sh):
    pip install --extra-index-url https://google-coral.github.io/py-repo/ \
      "tflite-runtime>=2.5,<2.6" "pycoral~=2.0"
    pip install 'numpy>=1.23,<2' --force-reinstall
  * OpenCV: prefer opencv-python 4.9.x (newer OpenCV wheels may require numpy 2.x which breaks PyCoral extensions)

High-level architecture

- Entry points
  * run_live_demo.sh -> launches live_tpu_camera.py in .venv
  * run_remote_verify.sh -> captures a still from rpicam and runs coral_classify.py
  * coral_classify.py -> classification example for a single image

- Libraries and runtime
  * Uses PyCoral (pycoral.utils, adapters) + tflite_runtime and libedgetpu.so to run on Coral Edge TPU
  * OpenCV (cv2) is used for live camera preview; PIL (Pillow) used for image resizing/format conversion

- Data layout
  * test_data/ contains sample models (.tflite), label files and images used by examples
  * demo_out/ is used by run_remote_verify.sh to store captured artifacts like camera_verify.jpg

Key conventions and gotchas

- Local venv: scripts assume a local .venv at the repo root and call ./.venv/bin/python. Keep the venv at .venv if you intend to use the helper scripts as-is.
- Python & package pins: PyCoral wheels are sensitive to the numpy major version. Use numpy < 2 and the pinned tflite-runtime / pycoral versions noted in run_remote_verify.sh.
- OpenCV compatibility: Use opencv-python 4.9.x to avoid numpy 2.x dependency issues with PyCoral; newer OpenCV wheels may require numpy 2.x.
- Model invocation: coral_classify.py uses make_interpreter(*model.split('@')) so model strings can include an optional device suffix (e.g. model.tflite@usb). Follow that pattern when specifying devices.
- Camera behavior: live_tpu_camera accepts --camera or picks TPU_DEMO_CAMERA env var. It supports a --stride option (run inference every N frames) to smooth preview vs inference frequency tradeoffs.
- Shell scripts: run_* scripts use set -euo pipefail and rely on local .venv. They also document required system tools (rpicam-hello, rpicam-still) when running on Raspberry Pi.
- demo_out: Example outputs and verification artifacts are placed in demo_out/; scripts create the directory if needed.

Where to look next

- Start with run_live_demo.sh and run_remote_verify.sh for practical usage and environment hints.
- Inspect test_data/ for compatible .tflite models and labels to exercise the demos.

Assistant/CI config files

- No CLAUDE.md, .cursorrules, AGENTS.md, .windsurfrules, CONVENTIONS.md, or other AI assistant config files were found. Add any project-specific assistant rules here if needed.

If you'd like changes

If any additional usage examples, common troubleshooting steps (e.g., udev rules for the Coral USB), or a requirements.txt / pyproject.toml should be added to the repository, I can add them or expand this instructions file. Let me know which areas to cover.