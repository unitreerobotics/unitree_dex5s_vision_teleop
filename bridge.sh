#!/usr/bin/env bash
set -euo pipefail

# Wrapper for the external Unitree Dex5-S DDS bridge (not distributed in this repository).
# Obtain the bridge package from Unitree Robotics and set DEX5_BRIDGE_DIR to its root directory.
BRIDGE="${DEX5_BRIDGE_DIR:-}"
if [[ -z "$BRIDGE" || ! -x "$BRIDGE/bin/dex5_lonicera" ]]; then
  cat >&2 <<'EOF'
Dex5-S DDS bridge is not bundled in this open-source repository.

To control physical hardware:
  1. Obtain the Dex5-S bridge package from Unitree Robotics.
  2. Set DEX5_BRIDGE_DIR=/path/to/dex5_lonicera_package
  3. Run: ./bridge.sh <bridge-args>  (or start the bridge directly from its own directory)
EOF
  exit 1
fi

cd "$BRIDGE/bin"
export LD_LIBRARY_PATH="$BRIDGE/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec ./dex5_lonicera "$@"
