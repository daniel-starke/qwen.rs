# qwen.rs profile for Muse-Glimmer-1.5-30B on the discrete GPU (RTX 5070 Ti) with its DFlash2
# drafter, from two runs of --tune-profile: --ctx 131072, 192 tokens per trial, 3 rounds, agentic
# coding conversation
#
# Measured with these settings:
#   depth 3981    nothink: 154 tok/s (4.3 tok/step); think: 177 tok/s (5.0 tok/step)
#   depth 16208   nothink: 157 tok/s; think: 156 tok/s
#   depth 65284   nothink: 155 tok/s; think: 145 tok/s
#   depth 129265  nothink: 144 tok/s; depth 129702  nothink: 102 tok/s, think: 94 tok/s (another text)
# 3 drafts instead of 15 are up to 45 % slower; no other count and no cut-off is faster by more than
# the runs differ. Context drafts by match length instead of expected gain are 1 to 12 % slower from
# 65000 tokens on.
#
# Sampling is the model card's, the same with thinking and without. The QWEN_* knobs are this machine's:
# rerun --tune-profile on another one. Format and precedence: crates/server/src/profile.rs.

[nothink]
temperature = 1.0
top_p = 0.95
top_k = 64
min_p = 0.0
presence_penalty = 0.0
frequency_penalty = 0.0
repetition_penalty = 1.0
QWEN_DFLASH_N = 15
QWEN_DFLASH_PMIN = 0
QWEN_SUFFIX_EV = 1

[think]
temperature = 1.0
top_p = 0.95
top_k = 64
min_p = 0.0
presence_penalty = 0.0
frequency_penalty = 0.0
repetition_penalty = 1.0
QWEN_DFLASH_N = 15
QWEN_DFLASH_PMIN = 0
QWEN_SUFFIX_EV = 1
