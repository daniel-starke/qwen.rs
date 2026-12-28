#!/bin/sh
# Compiles the kernels with the `glslc` on the PATH and writes `spv.sha256`
# (checked by a test). Run it here.
set -e
o() { glslc -fshader-stage=compute -O --target-env=vulkan1.3 "$@"; }
g() { out=$1; src=$2; shift 2; o "$@" "$src.glsl" -o "$out.spv"; o "$@" "$src.glsl" -M -MT "$out.spv" >> spv.deps; }
rm -f spv.deps
for k in snake conv taps ispec ola delta_conv refine nf_tone nf_cell; do g $k $k; done
long="-DN=4096u -DBITS=12u -DHOP=480u"
short="-DN=1024u -DBITS=10u -DHOP=192u"
g nf_spec_l nf_spec $long
g nf_back_l nf_back $long
g nf_spec_s nf_spec $short
g nf_back_s nf_back $short
g ola_s ola $short
c=../../../chat/src/shaders
g act $c/act
g act_n $c/act -DNORM
g small $c/gemm
g rate $c/rate
for k in recur_inv recur_big; do g $k $c/$k -DWHOLE; done
g heads $c/pl_heads -DTEXT
g att att
i=../../../imagegen/src/shaders
g mul $i/mul_i
g mul_w $i/mul_i -DF32
g glu $i/pre -DGLU
. ../../../../scripts/spvhash.sh
