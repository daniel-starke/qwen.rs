#!/bin/sh
# Compiles the kernels with the `glslc` on the PATH and writes `spv.sha256`
# (checked by a test). Run it here.
set -e
o() { glslc -fshader-stage=compute -O --target-env=vulkan1.3 "$@"; }
g() { out=$1; src=$2; shift 2; o "$@" "$src.glsl" -o "$out.spv"; o "$@" "$src.glsl" -M -MT "$out.spv" >> spv.deps; }
rm -f spv.deps
for k in gemm gemmh had elem norm conv recur soft scale gptq near ridge seek_gu seek_dn trellis chain chol fit act act_nv kl mulh gramh levels; do g $k $k; done
. ../../../../scripts/spvhash.sh
