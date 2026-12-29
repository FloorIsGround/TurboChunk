#!/usr/bin/env bash
# End-to-end verification of ChunkTurbo (pure-Blood library, Marrow v0.3.23 mod with
# parallel_terrain workers, .clot fuse, fuzzing, and optional native GPU backends) using
# self-cleaning temporary directories.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Auto-select newest local Marrow runtime (0.3.23 -> git-8391aaed4b -> git-2988e34415 -> 0.3.22 -> 0.3.20 -> 0.3.17) + matching Blood toolchain.
if [[ -z "${MARROW_BIN:-}" ]]; then
    for cand in \
        "$HOME/.local/share/marrow/runtimes/0.3.23" \
        "$HOME/.local/share/marrow/runtimes/git-8391aaed4b" \
        "$HOME/.local/share/marrow/runtimes/git-2988e34415" \
        "$HOME/.local/share/marrow/runtimes/0.3.22" \
        "$HOME/.local/share/marrow/runtimes/0.3.20" \
        "$HOME/.local/share/marrow/runtimes/0.3.17"; do
        if [[ -x "$cand/bin/marrow" ]]; then
            MARROW_BIN="$cand/bin/marrow"
            export MARROW_SDK="${MARROW_SDK:-$cand/sdk}"
            export MARROW_LIB="${MARROW_LIB:-$cand/lib/libmarrow.so}"
            if [[ -z "${MARROW_BLOOD:-}" ]]; then
                if [[ "$cand" == */0.3.23 && -x "$HOME/.blood/toolchains/v0.0.26/blood" ]]; then
                    export MARROW_BLOOD="$HOME/.blood/toolchains/v0.0.26/blood"
                    export BLOOD_TOOLCHAIN="${BLOOD_TOOLCHAIN:-0.0.26}"
                elif [[ -x "$HOME/.blood/toolchains/v0.0.25/blood" ]]; then
                    export MARROW_BLOOD="$HOME/.blood/toolchains/v0.0.25/blood"
                    export BLOOD_TOOLCHAIN="${BLOOD_TOOLCHAIN:-0.0.25}"
                fi
            fi
            break
        fi
    done
fi
if [[ -z "${MARROW_BIN:-}" ]]; then
    MARROW_BIN="marrow"
    export MARROW_SDK="${MARROW_SDK:-$HOME/.local/share/marrow/sdk}"
    export MARROW_LIB="${MARROW_LIB:-$HOME/.local/share/marrow/lib/libmarrow.so}"
fi

export PATH="$HOME/.blood/bin:$HOME/.local/bin:$PATH"
export BLOOD_CC="${BLOOD_CC:-$HOME/.local/bin/clang-blood}"
BLOOD_BIN="${MARROW_BLOOD:-blood}"

echo "==> Toolchain: $("$MARROW_BIN" --version) | $("$BLOOD_BIN" --version)"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/chunk-turbo-verify.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "==> 1. Marrow dependency DAG"
"$MARROW_BIN" tree "$ROOT/mods"

echo "==> 2. Sandbox check & pack on chunk_turbo_lib"
"$MARROW_BIN" check "$ROOT/mods/chunk_turbo_lib" --sandbox
"$MARROW_BIN" pack "$ROOT/mods/chunk_turbo_lib" -o "$TMP/pack_lib" --json

echo "==> 3. Staged Blood check & unit/SimHost tests (chunk_turbo_lib + chunk_turbo_mod)"
WS="$TMP/ws"
mkdir -p "$WS/mods"
cp -R "$MARROW_SDK"/* "$WS/"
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
(cd "$WS" && "$BLOOD_BIN" --no-color --db "$TMP/db" check chunk_turbo_lib && "$BLOOD_BIN" --no-color --db "$TMP/db" test chunk_turbo_lib)
(cd "$WS" && "$BLOOD_BIN" --no-color --db "$TMP/db" check chunk_turbo_mod && "$BLOOD_BIN" --no-color --db "$TMP/db" test chunk_turbo_mod)
"$MARROW_BIN" check "$WS" --strict-wiring

echo "==> 4. Fuse & compile .clot (MC 26.4.1, --release)"
"$MARROW_BIN" fuse "$ROOT/mods" -o "$TMP/chunk-turbo.clot" --mc 26.4.1 --compile --release --db "$TMP/fuse-db"

echo "==> 5. Inspect .clot"
"$MARROW_BIN" inspect "$TMP/chunk-turbo.clot"

echo "==> 6. Black-box fuzzing compiled .clot"
"$MARROW_BIN" fuzz --clot "$TMP/chunk-turbo.clot" --dll "$MARROW_LIB" --runs 40 --steps 40 --fault-rate 0.1

echo "==> All Marrow v0.3.23 & Blood verification gates passed (temp files auto-cleaned)."
