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
g heads_q heads -DQ8
g ix_k ix
for i in 0 1 2 3; do g att1_$i att1 -DSTEP=$i; done
g kv_store kv_copy -DSTORE
g act_n act -DNORM
for k in gemm gemm16 gemv glu quant mid add heads norm small page store loop pick; do g pl_$k pl_$k; done
for k in conv att; do g df_$k df_$k; done
g df_heads df_heads -DTREE
g pl_emb pl_add -DEMB
g act_t act -DNORM -DSUMS
g pl_recur recur -DRATES
# trees of drafts
g pl_recur_t recur -DRATES -DWALK
g recur_t recur -DWALK
g hist_t hist -DWALK
g conv_t conv -DTREE
# a piece's recurrence in blocks
for k in conv_big recur_inv recur_big; do g $k $k; done
g pl_att1_t0 pl_att1 -DSTEP=0 -DTREE -DONE
g pl_att1_t1 pl_att1 -DSTEP=1 -DTREE
g pl_move mu_move
g pl_quant_t pl_quant -DSUMS
g pl_gemm_glu pl_gemm -DGLU
g pl_heads_q pl_heads -DQ8
g pl_att mu_att -DDA=256u
for k in tn_put tn_gemv tn_gemm q3_put q3_gemv q3_norm peaks tops; do g $k $k; done
for i in 0 1; do g pl_att1_$i pl_att1 -DSTEP=$i; done
# Muse-Glimmer: heads of 128, norms with other epsilons, some of them behind a layer's parts
mu="-DDA=128u -DEPS=1e-5"
g mu_heads mu_heads $mu -DQUERY=3.87
g mu_act act $mu -DNORM -DPOST -DPOST_EPS=1e-8
g mu_emb pl_norm $mu -DEMB
g mu_norm pl_norm $mu
g mu_add pl_norm -DEPS=1e-8 -DADD
g mu_quant pl_quant -DVEC=128
g mu_page pl_page $mu
g mu_store pl_store $mu
g mu_cap copy -DCAP=20.0 -DOUT=0.19611613513818404
g mu_att mu_att $mu
g mu_att_w mu_att $mu -DWINDOW
for i in 0 1; do
	g mu_att1_$i pl_att1 $mu -DQ8 -DTREE -DEIGHTHS -DSTEP=$i
	g mu_att1_w$i pl_att1 $mu -DQ8 -DTREE -DEIGHTHS -DWINDOW -DSTEP=$i
done
# its drafter: blocks of 16, a width of which 1024 is no divisor
g mu_raw pl_add -DEMB -DVEC=128u
g mu_sum pl_add -DVEC=128u
g mu_dfconv df_conv -DVEC=128u
g mu_dfheads df_heads $mu -DTREE
g mu_move mu_move $mu
g mu_dfmove mu_move $mu -DRING=2304u
g mu_dfatt df_att -DN=16u
# its vision tower
g vm_norm vis_norm -DW=1536 -DEPS=1e-5
g vm_first vis_norm -DW=1536 -DEPS=1e-5 -DPLUS
g vm_heads vis_heads
g vm_att ../../../imagegen/src/shaders/dit_att -DHD=96u -DSEEN
g vm_mul ../../../imagegen/src/shaders/mul_f -DTHEN
. ../../../../scripts/spvhash.sh
