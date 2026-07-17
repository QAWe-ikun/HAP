#!/usr/bin/env bash
set -euo pipefail

systemctl --user stop sage-trellis.service
echo "TRELLIS stopped."
