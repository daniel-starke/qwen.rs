# qwen.rs profile for Loyal-6GB on the discrete GPU (RTX 5070 Ti) with Qwen3.8-27B's DFlash2
# drafter, from --tune-profile: --ctx 32768, 192 tokens per trial, 3 rounds, agentic coding conversation
#
# Measured, the tuned settings of each depth and mode:
#   depth 3859   nothink: 232 tok/s (3.68 tok/step); think: 241 tok/s (3.82 tok/step)
#   depth 16153  nothink: 296 tok/s (5.02 tok/step); think: 211 tok/s (3.65 tok/step)
#   depth 31210  nothink: 307 tok/s (5.71 tok/step); think: 236 tok/s (4.33 tok/step)
# A tree of 7 drafts at most is as fast as one of 15 on short contexts and up to 4 % faster on long
# ones: calls of more than 8 positions cost this model 40 % more.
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
