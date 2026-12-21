#!/bin/sh
# Sourced at the end of a shader directory's build.sh, in that directory.
# Reads `spv.deps` (glslc -M lines, one per kernel) and writes `spv.sha256`:
# the sources of each kernel, then the SHA-256 of build.sh, of every source
# and of every kernel. `offload::spvcheck` compares it with the files, so a
# test fails when a .glsl changed but build.sh did not run.
set -e
{
	echo "# Written by build.sh: the sources of each kernel, then the SHA-256 of every file."
	sort spv.deps
	{
		echo build.sh
		sed 's/:/ /' spv.deps | tr ' ' '\n'
	} | grep -v '^$' | sort -u | while read -r f; do sha256sum "$f" | sed 's/ \*/  /'; done
} > spv.sha256
rm spv.deps
