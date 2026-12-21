#!/bin/sh
# Compiles the kernels with the `glslc` on the PATH and writes `spv.sha256`
# (checked by a test). Run it here.
set -e
o() { glslc -fshader-stage=compute -O --target-env=vulkan1.3 "$@"; }
g() { out=$1; src=$2; shift 2; o "$@" "$src.glsl" -o "$out.spv"; o "$@" "$src.glsl" -M -MT "$out.spv" >> spv.deps; }
rm -f spv.deps
for k in dit_ln dit_gate dit_glu dit_qkv dit_att te_qkv mul had gram unit lin rms vae_conv vae_norm vae_shuf vae_att; do g $k $k; done
g mul_tc mul -DTC
g mul_tc2 mul -DTC -DTWO
g dec dec
g dec2 dec -DTWO
g dit_ln_f dit_ln -DF32
g rms_f rms -DF32
g bf bf
g bf_h bf -DH
g h3_mod h3_mod
g h3_mod_f h3_mod -DF32
g gn gn
g vit vit
. ../../../../scripts/spvhash.sh
