#!/bin/sh
# Compiles the kernels with the `glslc` on the PATH and writes `spv.sha256`
# (checked by a test). Run it here.
set -e
o() { glslc -fshader-stage=compute -O --target-env=vulkan1.3 "$@"; }
g() { out=$1; src=$2; shift 2; o "$@" "$src.glsl" -o "$out.spv"; o "$@" "$src.glsl" -M -MT "$out.spv" >> spv.deps; }
rm -f spv.deps
# 1e-6 / 64^2: the residual is a 64th of the trained one
eps="-DEPS=2.44140625e-10"
for k in mel silu split time norm8 round8 mul8 att8 keep embed heads look hear normw8 few8 gather; do g $k $k $eps; done
for k in add mean all taps out; do g edge_$k edge_$k; done
g gelu gelu
i=../../../ocr/src/shaders
for k in mul pick; do g $k $i/$k $eps; done
g thin $i/lay_dw
g norm16 norm8 $eps -DHALF
g copy ../../../chat/src/shaders/copy
. ../../../../scripts/spvhash.sh
