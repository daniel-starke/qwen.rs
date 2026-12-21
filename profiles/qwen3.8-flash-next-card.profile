# qwen.rs profile, written by --tune-profile on 2026-12-20
# model Qwen3.8-Flash-Next (Card(8)), context 262144, 24 logical CPUs, windows
# 96 tokens per trial, 2 rounds, depths [6446, 16384, 65536, 261024], 9 min
#
# Measured (decode, agentic coding conversation at each depth):
#   depth 6446 nothink: 44.49 tok/s (2.87 tok/step) tuned, 38.68 with the defaults; prefill 2099 tok/s
#   depth 6446 think: 39.64 tok/s (1.28 tok/step) tuned, 37.54 with the defaults; prefill 2099 tok/s
#   depth 16107 nothink: 33.06 tok/s (3.29 tok/step) tuned, 33.92 with the defaults; prefill 2209 tok/s
#   depth 16107 think: 40.93 tok/s (1.60 tok/step) tuned, 36.39 with the defaults; prefill 2209 tok/s
#   depth 65061 nothink: 44.62 tok/s (2.80 tok/step) tuned, 41.44 with the defaults; prefill 2838 tok/s
#   depth 65061 think: 35.30 tok/s (1.28 tok/step) tuned, 30.16 with the defaults; prefill 2838 tok/s
#   depth 259698 nothink: 45.66 tok/s (4.72 tok/step) tuned, 38.83 with the defaults; prefill 2696 tok/s
#   depth 259698 think: 30.52 tok/s (2.44 tok/step) tuned, 33.60 with the defaults; prefill 2696 tok/s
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
QWEN_MTP_N = 7
QWEN_MTP_PMIN = 0
QWEN_SUFFIX_EV = 1

[think]
temperature = 1.0
top_p = 0.95
top_k = 20
min_p = 0.0
presence_penalty = 0.0
frequency_penalty = 0.0
repetition_penalty = 1.0
QWEN_MTP_N = 7
QWEN_MTP_PMIN = 0
QWEN_SUFFIX_EV = 1

[think@10240]
QWEN_MTP_N = 5
QWEN_MTP_PMIN = 0.1
QWEN_SUFFIX_EV = 0

[nothink@32768]
QWEN_MTP_N = 2

[think@32768]
QWEN_MTP_N = 3
QWEN_MTP_PMIN = 0
QWEN_SUFFIX_EV = 1

[nothink@130048]
QWEN_MTP_N = 7

[think@130048]
QWEN_MTP_N = 7
QWEN_MTP_PMIN = 0.02
