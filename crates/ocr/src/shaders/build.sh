#!/bin/sh
# Compiles the kernels with the `glslc` on the PATH and writes `spv.sha256`
# (checked by a test). Run it here.
set -e
o() { glslc -fshader-stage=compute -O --target-env=vulkan1.3 "$@"; }
g() { out=$1; src=$2; shift 2; o "$@" "$src.glsl" -o "$out.spv"; o "$@" "$src.glsl" -M -MT "$out.spv" >> spv.deps; }
rm -f spv.deps
eps="-DEPS=1e-5"
for k in norm lngelu heads_v heads att0 att1 few mul pick guess embed join; do g $k $k $eps; done
for k in col dw sum dense ln att look take mask box order half; do g lay_$k lay_$k; done
g lay_take_h lay_take -DHALF
i=../../../imagegen/src/shaders
g att $i/dit_att
g att_v $i/dit_att -DHD=64u
. ../../../../scripts/spvhash.sh
