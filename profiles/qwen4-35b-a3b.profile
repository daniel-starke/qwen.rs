# qwen.rs profile, written by --tune-profile on 2026-12-15
# model Qwen4-35B-A3B (Qwen4(8)), context 262144, 24 logical CPUs, windows
# 96 tokens per trial, 3 rounds, depths [6342, 16384, 65536, 261024], 4 min
#
# Measured (decode, agentic coding conversation at each depth):
#   depth 6342 nothink: 211.95 tok/s (1.92 tok/step) tuned, 194.48 with the defaults; prefill 5096 tok/s
#   depth 6342 think: 221.23 tok/s (1.91 tok/step) tuned, 210.44 with the defaults; prefill 5096 tok/s
#   depth 16098 nothink: 285.63 tok/s (3.61 tok/step) tuned, 214.41 with the defaults; prefill 6854 tok/s
#   depth 16098 think: 203.28 tok/s (1.71 tok/step) tuned, 188.71 with the defaults; prefill 6854 tok/s
#   depth 65083 nothink: 238.27 tok/s (3.24 tok/step) tuned, 208.43 with the defaults; prefill 6971 tok/s
#   depth 65083 think: 196.08 tok/s (1.69 tok/step) tuned, 183.84 with the defaults; prefill 6971 tok/s
#   depth 259918 nothink: 205.35 tok/s (2.94 tok/step) tuned, 182.50 with the defaults; prefill 6589 tok/s
#   depth 259918 think: 180.02 tok/s (2.16 tok/step) tuned, 175.01 with the defaults; prefill 6589 tok/s
#
# Sampling is the model's (the cards' sets unless --profile gave others);
# the QWEN_* knobs are this machine's: rerun --tune-profile on another one.
# Format and precedence: crates/server/src/profile.rs.

[nothink]
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0.0
presence_penalty = 1.5
frequency_penalty = 0.0
repetition_penalty = 1.0
QWEN_MTP_N = 5
QWEN_MTP_PMIN = 0.1
QWEN_SUFFIX_EV = 0

[think]
temperature = 1.0
top_p = 0.95
top_k = 20
min_p = 0.0
presence_penalty = 0.0
frequency_penalty = 0.0
repetition_penalty = 1.0
QWEN_MTP_PMIN = 0
QWEN_SUFFIX_EV = 1
QWEN_MTP_N = 2

[nothink@9216]
QWEN_MTP_N = 2

[think@130048]
QWEN_MTP_N = 3
QWEN_MTP_PMIN = 0.02
