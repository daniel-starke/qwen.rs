# Calibration songs (frozen)

A build of ACE Music v1 Flash's language model (`qcli DIR --card-build OUT`) is calibrated on
`songs.ids`: the prompts, plans, scores and music tokens of the 31 songs in `songs.txt`, written by a
4-bit build of the model itself (`acecheck lm-write`), three bytes a token, `FF FF FF` after a song.

**Never edit or regenerate these files**: a change moves every weight of a build and needs a new
measurement of its accuracy.

The descriptions and lyrics were written for this project. The songs that the accuracy is measured on
are not among them.
