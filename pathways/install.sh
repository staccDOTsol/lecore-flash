#!/bin/zsh
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
VAULT="${1:-}"
if [[ -z "$VAULT" || ! -d "$VAULT" ]]; then
  echo "usage: $0 /path/to/vault"
  exit 1
fi
DEST="$VAULT/.obsidian/plugins/stacc-pathways"
mkdir -p "$DEST"
cp "$SRC/manifest.json" "$SRC/main.js" "$SRC/styles.css" "$DEST/"
CONF="$VAULT/.obsidian/community-plugins.json"
mkdir -p "$VAULT/.obsidian"
python3 - <<PY
import json
from pathlib import Path
p = Path("$CONF")
try:
    data = json.loads(p.read_text() or "[]")
except Exception:
    data = []
if not isinstance(data, list):
    data = []
if "stacc-pathways" not in data:
    data.append("stacc-pathways")
p.write_text(json.dumps(data, indent=2) + "\n")
PY
echo "installed -> $DEST"
echo "enable Pathways in Obsidian if it is not already on"
