# qwen.rs profile for Qwen3.8-27B on the discrete GPU (RTX 5070 Ti), from --tune-profile:
# --ctx 32768, 192 tokens per trial, 3 rounds, agentic coding conversation, with the DFlash2 drafter;
# the MTP layer's knobs (QWEN_DRAFTER=mtp) from an earlier run
#
# Measured with these settings (15 drafts in a tree, no cut-off):
#   depth 3859   nothink: 190 tok/s (5.23 tok/step); think: 135 tok/s (3.77 tok/step)
#   depth 16153  nothink: 186 tok/s; think: 138 tok/s
#   depth 31210  nothink: 173 tok/s; think: 126 tok/s
# A cut-off of 0.1 at the last depth gave 6 % more there, but 0.5 % along 3000 tokens of a fixed text.
#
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
QWEN_DFLASH_N = 15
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
QWEN_DFLASH_N = 15
QWEN_DFLASH_PMIN = 0
QWEN_MTP_N = 7
QWEN_MTP_PMIN = 0
QWEN_SUFFIX_EV = 1
