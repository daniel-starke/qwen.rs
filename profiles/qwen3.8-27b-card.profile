# qwen.rs profile for Qwen3.8-27B on the discrete GPU (RTX 5070 Ti), from two runs of
# --tune-profile: --ctx 8192 (QWEN_DRAFTER=dflash) and --ctx 20480 (with the MTP layer),
# 96 tokens per trial, 3 rounds, agentic coding conversation
#
# Measured at depth 6446, tuned and with the defaults:
#   DFlash2    nothink: 134 tok/s (3.95 tok/step), 131; think: 88 tok/s (2.29 tok/step), 83
#   MTP layer  nothink: 125 tok/s (3.83 tok/step), 115; think: 90 tok/s (2.47 tok/step), 89
#
# The engine loads one of the two drafters, by the context asked for, and reads its knobs only.
# Sampling is the model's; the QWEN_* knobs are this machine's: rerun --tune-profile on another one.
# Format and precedence: crates/server/src/profile.rs.

[nothink]
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0.0
presence_penalty = 1.5
frequency_penalty = 0.0
repetition_penalty = 1.0
QWEN_DFLASH_N = 7
QWEN_DFLASH_PMIN = 0
QWEN_MTP_N = 7
QWEN_MTP_PMIN = 0.1
QWEN_SUFFIX_EV = 1

[think]
temperature = 1.0
top_p = 0.95
top_k = 20
min_p = 0.0
presence_penalty = 0.0
frequency_penalty = 0.0
repetition_penalty = 1.0
QWEN_DFLASH_N = 3
QWEN_DFLASH_PMIN = 0
QWEN_MTP_N = 7
QWEN_MTP_PMIN = 0
QWEN_SUFFIX_EV = 1
