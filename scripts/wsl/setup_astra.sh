#!/usr/bin/env bash
# One-time setup so Python inside WSL (Ubuntu) can read the Orbbec Astra (USB 2bc5:0401).
#
# Run INSIDE Ubuntu (WSL), from the project folder, AFTER the camera is attached with usbipd:
#     sudo bash scripts/wsl/setup_astra.sh
#
# What it does (each step is safe to repeat):
#   1. apt: python3-venv (to make a Python environment), libusb-1.0-0 (USB access used by Orbbec's driver),
#      libgles2 (MediaPipe's Linux library links to libGLESv2.so.2 even on CPU), libsm6 + libice6 (OpenCV's
#      Qt window plugin needs libSM.so.6 / libICE.so.6 to show windows through WSLg), curl + ca-certificates.
#   2. Downloads Orbbec's OpenNI2 runtime for Linux x64 into ~/orbbec_openni2, from Orbbec's official
#      ros_astra_camera repository at a FIXED commit, and checks every file's SHA-256 checksum.
#      Why Orbbec's build: Ubuntu's own libopenni2 does not recognise Orbbec cameras (vendor id 2bc5).
#   3. Installs ONE udev rule (copied from Orbbec's 56-orbbec-usb.rules) so programs can open the Astra
#      without sudo.
#   4. Adds the user to the `dialout` group, so the program may open the Kobuki base's USB serial port
#      (/dev/ttyUSB0 belongs to root:dialout). Takes effect after `wsl --shutdown` (Phase 9).
#   5. Creates a Python environment ~/photobot-venv with the project's packages (requirements.txt). It lives in
#      the Linux file system because a venv on /mnt/c is very slow. OpenNI2 is called through our own ctypes
#      wrapper (src/photobot/openni2_camera.py); the old `primesense` bindings crashed, see docs/DECISIONS.md.
# Nothing outside Ubuntu is changed.

set -euo pipefail

if [[ $EUID -ne 0 || -z "${SUDO_USER:-}" ]]; then
    echo "Run this with sudo from your normal user:  sudo bash scripts/wsl/setup_astra.sh" >&2
    exit 1
fi
USER_HOME=$(getent passwd "$SUDO_USER" | cut -d: -f6)
PROJECT_DIR=$(cd "$(dirname "$0")/../.." && pwd)
as_user() { sudo -u "$SUDO_USER" -H "$@"; }

# --- 1. Ubuntu packages -------------------------------------------------------------------------------
echo "== 1/5 Installing Ubuntu packages"
apt-get update -qq
apt-get install -y -qq python3-venv libusb-1.0-0 libgles2 libsm6 libice6 curl ca-certificates

# --- 2. Orbbec OpenNI2 runtime ------------------------------------------------------------------------
echo "== 2/5 Downloading Orbbec OpenNI2 runtime (x64) to $USER_HOME/orbbec_openni2"
COMMIT=210f530144314da7c70072215bacba12130d9b20   # orbbec/ros_astra_camera main, 2025-06-05
BASE="https://raw.githubusercontent.com/orbbec/ros_astra_camera/$COMMIT/include/openni2_redist/x64"
DEST="$USER_HOME/orbbec_openni2"
# file path (relative to the redist folder) and its expected SHA-256
FILES="
OpenNI.ini 3896e8f831c6a56576e9e93a2e5b3e1d3fa72041e7d01e1d7f23b7cd907e7eff
libOpenNI2.so 29e9cafea8fec360edf50f88e2afc5b4b793664d28b6d91e144095893f0efe17
OpenNI2/Drivers/liborbbec.so 116aade45a425af1dbbf50c1afec227c415594b78a187bf9bd2c2254c56fee3e
OpenNI2/Drivers/orbbec.ini bd8f6a89a7d9e659f2f6b998393b145eca7d33d1e499dd036ba914cd0dacce32
OpenNI2/Drivers/libOniFile.so 22f17086e5058904f5df76e7cffca9f37a914286f50467e76e78b0f62669cbab
OpenNI2/Drivers/OniFile.ini f50a20ca76350f8e5e81b50477714f9a1b1db9b49047f5089b90644526ba9505
"
as_user mkdir -p "$DEST/OpenNI2/Drivers"
echo "$FILES" | while read -r path sum; do
    [[ -z "$path" ]] && continue
    as_user curl -sfL -o "$DEST/$path" "$BASE/$path"
    echo "$sum  $DEST/$path" | sha256sum --check --quiet || { echo "Checksum FAILED for $path" >&2; exit 1; }
done
echo "   all files downloaded and checksums OK"

# --- 3. udev rule (USB permission) --------------------------------------------------------------------
echo "== 3/5 Installing USB permission rule for the Astra (2bc5:0401)"
RULE=/etc/udev/rules.d/56-orbbec-astra.rules
# Copied from line 1 of orbbec/ros_astra_camera/56-orbbec-usb.rules (Apache-2.0).
echo 'SUBSYSTEM=="usb", ATTR{idProduct}=="0401", ATTR{idVendor}=="2bc5", MODE:="0666", OWNER:="root", GROUP:="video", SYMLINK+="astra"' > "$RULE"
if udevadm control --reload-rules 2>/dev/null && udevadm trigger --subsystem-match=usb 2>/dev/null; then
    echo "   rule installed and applied"
else
    echo "   rule installed; udev is not running in this WSL, so it applies after: wsl --shutdown + re-attach"
fi
# Make the currently attached camera usable right away, whatever udev did.
for d in /sys/bus/usb/devices/*; do
    if [[ -f "$d/idVendor" && "$(cat "$d/idVendor")" == "2bc5" && "$(cat "$d/idProduct")" == "0401" ]]; then
        node=$(printf "/dev/bus/usb/%03d/%03d" "$(cat "$d/busnum")" "$(cat "$d/devnum")")
        chmod 0666 "$node" && echo "   current device $node is readable"
    fi
done

# --- 4. Serial port permission for the Kobuki base ------------------------------------------------------
echo "== 4/5 Allowing $SUDO_USER to open the Kobuki's serial port (group dialout)"
usermod -aG dialout "$SUDO_USER"
echo "   done; it takes effect after: wsl --shutdown (in PowerShell), then re-attach both USB devices"

# --- 5. Python environment ----------------------------------------------------------------------------
echo "== 5/5 Creating Python environment $USER_HOME/photobot-venv"
as_user python3 -m venv "$USER_HOME/photobot-venv"
as_user "$USER_HOME/photobot-venv/bin/pip" install -q --upgrade pip
# Only one OpenCV package may be installed; mediapipe brings opencv-contrib-python, so remove the headless one
# that an earlier version of this script installed.
as_user "$USER_HOME/photobot-venv/bin/pip" uninstall -y -q opencv-python-headless 2>/dev/null || true
as_user "$USER_HOME/photobot-venv/bin/pip" install -q -r "$PROJECT_DIR/requirements.txt"
as_user "$USER_HOME/photobot-venv/bin/python" -c "import numpy, cv2, mediapipe, serial; print('   numpy', numpy.__version__, ', OpenCV', cv2.__version__, ', MediaPipe', mediapipe.__version__, 'import OK')"

echo
echo "Setup finished. Next: ~/photobot-venv/bin/python scripts/wsl/astra_color_test.py"
