# qwen.rs profile for Loyal-6GB on the discrete GPU (RTX 5070 Ti) with Qwen3.8-27B's DFlash2
# drafter, from --tune-profile: --ctx 8192, 96 tokens per trial, 3 rounds, agentic coding conversation
#
# Measured with these settings (no other draft count or cut-off was more than 2 % faster):
#   depth 3782  nothink: 200 tok/s (3.28 tok/step); think: 182 tok/s (2.98 tok/step)
#   depth 6830  nothink: 356 tok/s (5.59 tok/step); think: 192 tok/s (3.20 tok/step)
#
# Sampling is the model card's: a presence penalty of 1.5 for conversations with tools. If the model
# changes names, ids or code that it has to repeat, lower it. The QWEN_* knobs are this machine's:
# rerun --tune-profile on another one. Format and precedence: crates/server/src/profile.rs.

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
QWEN_SUFFIX_EV = 1

[think]
temperature = 1.0
top_p = 0.95
top_k = 20
min_p = 0.0
presence_penalty = 1.5
frequency_penalty = 0.0
repetition_penalty = 1.0
QWEN_DFLASH_N = 7
QWEN_DFLASH_PMIN = 0
QWEN_SUFFIX_EV = 1
