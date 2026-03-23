#!/usr/bin/env bash
# Launch live Coral TPU + camera demo (OpenCV window on local Pi desktop).
set -euo pipefail
DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DEMO_DIR"
# Helps OpenCV/Qt use XWayland when the session is Wayland-based (common on Pi OS).
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
exec "${DEMO_DIR}/.venv/bin/python" "${DEMO_DIR}/live_tpu_camera.py" "$@"
