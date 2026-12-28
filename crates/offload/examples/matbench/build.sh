#!/bin/sh
# Compiles matbench's kernels with the `glslc` on the PATH and writes
# `spv.sha256` (checked by a test). Run it here.
set -e
o() { glslc -fshader-stage=compute -O --target-env=vulkan1.3 "$@"; }
g() { out=$1; src=$2; shift 2; o "$@" "$src.glsl" -o "$out.spv"; o "$@" "$src.glsl" -M -MT "$out.spv" >> spv.deps; }
rm -f spv.deps
g cm_w8 gemm_cm
g cm_w8f gemm_cm -DXF
g cm_w4 gemm_cm -DW4
g cm_w4f gemm_cm -DW4 -DXF
g dp_w8 gemm_dp
g dp_w4 gemm_dp -DW4
for w in 4 8; do
	g mv_w${w} gemv -DW$w
	g mv_w${w}h gemv -DW$w -DXH
	g mv_w${w}d gemv -DW$w -DDP
done
g vread vread
g cmmap cmmap
g cmmap8 cmmap8
# Qwen4-35B-A3B's work (q4.rs)
g ex_prep ex_prep
g ex_prepf ex_prep -DXF
g ex_gather ex_gather
for v in gu dn; do
	d=; [ $v = gu ] && d=-DGU
	g ex_$v ex_gemm $d
	g ex_${v}f ex_gemm $d -DXF
	g ex_${v}t ex_gemm $d -DTC
done
for k in ex_quant ex_sum on_route on_gu on_dn att idx topk; do g $k $k; done
g recur4 recur
g recur8 recur -DNV=2u
g recur32 recur -DCOL
g recur4a recur -DAHEAD
for i in 0 1 2; do g att1_$i att1 -DSTEP=$i; done
g peak_i8 peak -DCMI
g peak_f16 peak -DCMF
g peak_f16h peak -DCMF -DHSUM
g peak_dp peak
# ternary GEMVs (tern.rs)
g tern tern
g tern_cm tern_cm
g tern_cms tern_cm -DSH
g tern_cl tern_cl
g tern_c3 tern_c3
g tern_c3s tern_c3 -DSM
g tern_c3b tern_c3 -DSB
g tern_c3h tern_c3h
g tern_c3p tern_c3h -DPF
# NVFP4 (nv.rs)
g nv_gemv nv_gemv
g nv_gemv_f nv_gemv -DXF
g nv_gemm nv_gemm
. ../../../../scripts/spvhash.sh
