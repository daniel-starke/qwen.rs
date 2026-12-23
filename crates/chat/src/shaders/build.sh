#!/bin/sh
# Compiles the kernels with the `glslc` on the PATH and writes `spv.sha256`
# (checked by a test). Run it here.
set -e
o() { glslc -fshader-stage=compute -O --target-env=vulkan1.3 "$@"; }
g() { out=$1; src=$2; shift 2; o "$@" "$src.glsl" -o "$out.spv"; o "$@" "$src.glsl" -M -MT "$out.spv" >> spv.deps; }
rm -f spv.deps
for k in embed norm act gemm gemv gemv_i gemv_t unpack mix mix1 conv hist rate recur inject route heads att_uni att_t ix_old idx topk kv_plan kv_copy ple ple_conv one_gu one_dn one_gut one_dnt fuse_norm fuse_add copy vis_mul vis_norm vis_rope vis_att; do g $k $k; done
for k in gemm gemv; do
	g ${k}_xf $k -DXF
	g ${k}_rt $k -DRT
done
g gemv_t_xf gemv_t -DXF
g gemv_im gemv_i -DMANY
g gemm_w gemm -DXF -DWF
g gemm_ws gemm -DSM -DXF -DWF
g mix_w mix -DWF
g mix1_t mix1 -DTC
g mix1_mid_t mix1 -DTC -DMID
g mix1_mid mix1 -DMID
g mix1_l mix1 -DLONG
g mix1_mid_l mix1 -DMID -DLONG
g route_k route -DKEEP
g gemm_x gemm -DSM
g vis_normw vis_norm -DWIDE
g gemm_xs gemm -DSM -DXF
for k in lists fetch gather sum; do g ex_$k ex_$k; done
g ex_gu ex_gemm -DGU
g ex_dn ex_gemm
g ex_gut ex_gemm -DGU -DTC
g ex_dnt ex_gemm -DTC
g ix_q ix -DQUERY
g ix_k ix
for i in 0 1 2 3; do g att1_$i att1 -DSTEP=$i; done
g act_n act -DNORM
for k in gemm gemv glu quant add heads att norm small page loop pick; do g pl_$k pl_$k; done
for k in conv heads att; do g df_$k df_$k; done
g pl_emb pl_add -DEMB
g act_t act -DNORM -DSUMS
g pl_recur recur -DRATES
g pl_quant_t pl_quant -DSUMS
for k in tn_put tn_gemv tn_gemm q3_put q3_gemv q3_norm peaks; do g $k $k; done
for i in 0 1; do g pl_att1_$i pl_att1 -DSTEP=$i; done
. ../../../../scripts/spvhash.sh
