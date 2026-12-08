#!/usr/bin/env bash
set -euo pipefail

# Run on Daint inside the plotting uenv with plotenv activated.
# Usage: REPO=/path/to/quicc_dynavis bash postprocess_visu.sh [--force] [visu_dir]
repo=${REPO:-/ritom/scratch/cscs/lyuan/quicc_dynavis}
exec "${PYTHON:-python}" - "$repo" "$@" <<'PY'
import argparse
import ast
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path, help=argparse.SUPPRESS)
parser.add_argument("visu", nargs="?", default=Path("."), type=Path)
parser.add_argument("--force", action="store_true", help="Replace an existing NPZ after extraction succeeds.")
args = parser.parse_args()
visu = args.visu
source = args.repo / "scripts/lumi/extract_fields_curl_udotgradu.py"
tree = ast.parse(source.read_text(), filename=str(source))
# Load the extractor without running its hard-coded example.
tree.body = [
    node for node in tree.body
    if not (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "extract_fields_with_curl"
    )
]
namespace = {}
exec(compile(tree, str(source), "exec"), namespace)

snapshot = visu / "visState0000.hdf5"
output = visu / "vis_fields_0000.npz"
if output.exists() and not args.force:
    raise SystemExit(f"Output already exists: {output}")

with h5py.File(snapshot, "r") as state:
    include_curl = all(
        f"velocity_curl/velocity_curl_{axis}" in state
        for axis in ("r", "theta", "phi")
    )
print(f"Velocity curl available: {include_curl}", flush=True)

with TemporaryDirectory(prefix=".dynavis-", dir=visu) as temp:
    staged = Path(temp) / output.name
    namespace["extract_fields_with_curl"](
        snapshot, staged, include_curl=include_curl, include_udotgradu_mag=True
    )
    if args.force:
        staged.replace(output)
    else:
        output.hardlink_to(staged)
print(f"Saved {output}")
PY
