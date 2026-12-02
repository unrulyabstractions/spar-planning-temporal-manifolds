#!/usr/bin/env bash
# Driver for box_job.sh: phase J (plain instructions, no edits).
set -euo pipefail
cd "$(dirname "$0")"
PHASES=J bash box_cd.sh
