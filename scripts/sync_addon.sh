#!/usr/bin/env bash
# Sync custom_components/wattology into wattology_installer/payload/wattology
# and keep manifest.json and wattology_installer/config.yaml versions in lockstep.
#
# Usage:
#   ./scripts/sync_addon.sh           # sync using version from manifest.json
#   ./scripts/sync_addon.sh 0.2.0     # bump version in both files, then sync
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${REPO_ROOT}/custom_components/wattology"
DEST="${REPO_ROOT}/wattology_installer/payload/wattology"
MANIFEST="${SRC}/manifest.json"
ADDON_CFG="${REPO_ROOT}/wattology_installer/config.yaml"

if [ $# -ge 1 ]; then
    NEW_VER="$1"
    python3 -c '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text(encoding="utf-8"))
d["version"] = sys.argv[2]
p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
' "${MANIFEST}" "${NEW_VER}"
fi

VERSION="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["version"])' "${MANIFEST}")"

# Sync version into custom_components/wattology/const.py and wattology_installer/config.yaml
python3 -c '
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
ver = sys.argv[2]
text = p.read_text(encoding="utf-8")
updated, n = re.subn(r"^INTEGRATION_VERSION\s*=\s*.*$", f"INTEGRATION_VERSION = \"{ver}\"", text, count=1, flags=re.M)
if n != 1:
    raise SystemExit(f"Expected 1 INTEGRATION_VERSION line in {p}, found {n}")
p.write_text(updated, encoding="utf-8")
' "${SRC}/const.py" "${VERSION}"

python3 -c '
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
ver = sys.argv[2]
text = p.read_text(encoding="utf-8")
updated, n = re.subn(r"^version:\s*.*$", f"version: \"{ver}\"", text, count=1, flags=re.M)
if n != 1:
    raise SystemExit(f"Expected 1 version line in {p}, found {n}")
p.write_text(updated, encoding="utf-8")
' "${ADDON_CFG}" "${VERSION}"

mkdir -p "${DEST}"
rsync -a --delete \
    --exclude '__pycache__/' \
    --exclude '*.py[cod]' \
    --exclude '.DS_Store' \
    "${SRC}/" "${DEST}/"

echo "Synced Wattology v${VERSION} -> ${DEST}"
