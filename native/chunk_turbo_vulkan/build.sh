#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$DIR/build}"
mkdir -p "$OUT_DIR"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/chunk-turbo-vk-build.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

SPV_H="$OUT_DIR/chunk_turbo_vk_spv.h"
if [[ ! -f "$SPV_H" || "$DIR/chunk_turbo_terrain.comp" -nt "$SPV_H" ]]; then
    # Locate glslangValidator or glslc; if missing, fetch official Khronos glslang release into temp dir.
    GLSLANG=""
    if command -v glslangValidator >/dev/null 2>&1; then
        GLSLANG="$(command -v glslangValidator)"
    elif command -v glslang >/dev/null 2>&1; then
        GLSLANG="$(command -v glslang)"
    elif command -v glslc >/dev/null 2>&1; then
        GLSLANG="$(command -v glslc)"
    else
        echo "==> Fetching official Khronos glslang 16.7.0 into temp dir..."
        gh release download 16.7.0 --repo KhronosGroup/glslang \
            --pattern "glslang-16.7.0-linux-x86_64-release.tar.gz" --dir "$TMP"
        tar -xzf "$TMP/glslang-16.7.0-linux-x86_64-release.tar.gz" -C "$TMP"
        GLSLANG="$TMP/bin/glslangValidator"
        if [[ ! -x "$GLSLANG" ]]; then
            GLSLANG="$TMP/bin/glslang"
        fi
    fi

    echo "==> Compiling Vulkan GLSL 460 compute shader -> SPIR-V via $(basename "$GLSLANG")..."
    SPV="$TMP/chunk_turbo_terrain.spv"
    if [[ "$(basename "$GLSLANG")" == "glslc" ]]; then
        "$GLSLANG" --target-env=vulkan1.2 -O -fshader-stage=compute "$DIR/chunk_turbo_terrain.comp" -o "$SPV"
    else
        "$GLSLANG" --target-env vulkan1.2 -V "$DIR/chunk_turbo_terrain.comp" -o "$SPV"
    fi

    echo "==> Embedding SPIR-V words into $SPV_H..."
    python3 - "$SPV" "$SPV_H" <<'PY'
import pathlib, struct, sys
data = pathlib.Path(sys.argv[1]).read_bytes()
assert len(data) % 4 == 0
words = struct.unpack(f"<{len(data)//4}I", data)
out = [
    "#ifndef CHUNK_TURBO_VK_SPV_H",
    "#define CHUNK_TURBO_VK_SPV_H",
    "#include <stdint.h>",
    f"static const uint32_t CT_VK_TERRAIN_SPV_WORDS = {len(words)}u;",
    "static const uint32_t CT_VK_TERRAIN_SPV[] = {",
]
for i in range(0, len(words), 8):
    chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+8])
    out.append(f"    {chunk},")
out.append("};")
out.append("#endif")
pathlib.Path(sys.argv[2]).write_text("\n".join(out) + "\n")
print(f"Embedded {len(data)} bytes ({len(words)} SPIR-V words)")
PY
fi

echo "==> Compiling cross-vendor Vulkan Compute host library (dlopen libvulkan.so.1)..."
gcc -O3 -std=c11 -Wall -Wextra -fPIC -shared \
    -I"$OUT_DIR" -I"$DIR" \
    "$DIR/chunk_turbo_vk_host.c" \
    -o "$OUT_DIR/libchunk_turbo_vulkan.so" -ldl -lm

ls -lh "$OUT_DIR/libchunk_turbo_vulkan.so"
