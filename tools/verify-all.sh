#!/usr/bin/env bash
# End-to-end verification of ChunkTurbo (pure-Blood library, Marrow mod, .clot fuse,
# fuzzing, and optional CUDA GPU backend) using self-cleaning temporary directories.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export BLOOD_CC="${BLOOD_CC:-$HOME/.local/bin/clang-blood}"
export MARROW_LIB="${MARROW_LIB:-$HOME/.local/share/marrow/lib/libmarrow.so}"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/chunk-turbo-verify.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "==> 1. Marrow dependency DAG"
marrow tree "$ROOT/mods"

echo "==> 2. Sandbox check & pack on chunk_turbo_lib"
marrow check "$ROOT/mods/chunk_turbo_lib" --sandbox
marrow pack "$ROOT/mods/chunk_turbo_lib" -o "$TMP/pack_lib" --json

echo "==> 3. Staged Blood check & unit/SimHost tests (chunk_turbo_lib + chunk_turbo_mod)"
WS="$TMP/ws"
mkdir -p "$WS/mods"
cp -R "$HOME/.local/share/marrow/sdk"/* "$WS/"
cp -R "$ROOT/mods/chunk_turbo_lib" "$WS/mods/chunk_turbo_lib"
cp -R "$ROOT/mods/chunk_turbo_mod" "$WS/mods/chunk_turbo_mod"
sed -i 's|unloaded: \["marrow.blood"\]|unloaded: ["mods/chunk_turbo_lib/marrow.blood"]|' "$WS/mods/chunk_turbo_lib/package.blood"
sed -i 's|unloaded: \["marrow.blood"\]|unloaded: ["mods/chunk_turbo_mod/marrow.blood"]|' "$WS/mods/chunk_turbo_mod/package.blood"
python3 - "$WS/workspace.blood" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
t = p.read_text()
idx = t.rfind("]")
before = t[:idx].rstrip()
if not before.endswith(","): before += ","
p.write_text(before + '\n        "mods/chunk_turbo_lib",\n        "mods/chunk_turbo_mod"\n    ]\n}\n')
PY
(cd "$WS" && blood --no-color --db "$TMP/db" check chunk_turbo_lib && blood --no-color --db "$TMP/db" test chunk_turbo_lib)
(cd "$WS" && blood --no-color --db "$TMP/db" check chunk_turbo_mod && blood --no-color --db "$TMP/db" test chunk_turbo_mod)

echo "==> 4. Fuse & compile .clot (MC 26.4.1, --release)"
marrow fuse "$ROOT/mods" -o "$TMP/chunk-turbo.clot" --mc 26.4.1 --compile --release --db "$TMP/fuse-db"

echo "==> 5. Inspect .clot"
marrow inspect "$TMP/chunk-turbo.clot"

echo "==> 6. Black-box fuzzing compiled .clot"
marrow fuzz --clot "$TMP/chunk-turbo.clot" --dll "$MARROW_LIB" --runs 40 --steps 40 --fault-rate 0.1

echo "==> All Marrow & Blood verification gates passed (temp files auto-cleaned)."
