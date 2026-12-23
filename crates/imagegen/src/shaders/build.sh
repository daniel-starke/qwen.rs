#!/bin/sh
# Compiles the kernels with the `glslc` on the PATH and writes `spv.sha256`
# (checked by a test). Run it here.
set -e
o() { glslc -fshader-stage=compute -O --target-env=vulkan1.3 "$@"; }
g() { out=$1; src=$2; shift 2; o "$@" "$src.glsl" -o "$out.spv"; o "$@" "$src.glsl" -M -MT "$out.spv" >> spv.deps; }
rm -f spv.deps
for k in dit_ln dit_gate dit_glu dit_qkv dit_att te_qkv mul_f had gram unit lin rms vae_conv vae_act vae_mm vae_norm vae_shuf vae_qkv vae_att; do g $k $k; done
g mul_tc mul
g mul_tc2 mul -DTWO
g dec dec
g dec2 dec -DTWO
g mul_i mul_i
g dec_i dec_i
g dec2_i dec_i -DTWO
g pre pre
g pre_ln pre -DLN
g pre_gln pre -DLN -DGATE
g pre_glu pre -DGLU
g pre_rms pre -DRMS
g pre_grms pre -DRMS -DGATE
g dit_qkv_i dit_qkv -DI8
g dit_qkv_hi dit_qkv -DHY -DI8
g te_qkv_i te_qkv -DHY -DI8
g dit_att_i dit_att -DI8
g dit_gate_h dit_gate -DHY
g dit_ln_f dit_ln -DF32
g rms_f rms -DF32
g bf bf
g bf_h bf -DH
g h3_mod h3_mod
g h3_mod_f h3_mod -DF32
g gn gn
g vit vit
. ../../../../scripts/spvhash.sh
