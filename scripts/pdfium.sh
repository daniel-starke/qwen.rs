#!/usr/bin/env bash
# Fetch pdfium, which draws the pages of PDF files for text recognition, and put it where qcli looks for it.
#
#   scripts/pdfium.sh [DIR] [PLATFORM]
#
# DIR: the directory of qcli, target/release by default. The library goes there, and the licenses of what is in
# it into DIR/pdfium-licenses. PLATFORM: win-x64, win-arm64, linux-x64, linux-arm64, linux-musl-x64,
# linux-musl-arm64, mac-x64 or mac-arm64; this machine's by default. On Windows it runs in Git Bash.
#
# The builds are those of github.com/bblanchon/pdfium-binaries without V8 and XFA: no scripts of a PDF run. A new
# version: VERSION and all sums here (the release's page has them), and part 4 of THIRD-PARTY-NOTICES.txt.
set -euo pipefail

VERSION=8230

sum_of() {
	case "$1" in
	win-x64) echo 87e9e231c61305fb571cd18e2fa19f9d95a2f3604bd2214a82153da9bfaebdfa ;;
	win-arm64) echo 30d2aa5c8f29a75bb3cb4c722c41231b4c81eb0712125f1fc36a19d08e6d5fe9 ;;
	linux-x64) echo c6574db9540041abed514ec5ab51a764a281b9c36bee764b81397ac39ead63a8 ;;
	linux-arm64) echo 2aa7b6864f8640a3d529ccbb9658c57c43a95eb311e0e6eafcf663dd44ae5842 ;;
	linux-musl-x64) echo 50762998ec053a83282581db234fec6bf1eb30cbed3e728b8cf4eab607ed37ac ;;
	linux-musl-arm64) echo ff20b9a082d600c456ce654ff5b392517d875b56275836f424f90d482f8e65bf ;;
	mac-x64) echo 2904d29403216a75542c0aa4e3a93854962f46d1ec5cbbc1dac4dd5a4c817a0d ;;
	mac-arm64) echo ff40366e606f1e8fc60a1bc263794f386ec6ce0c891f714d87f2e7c38e324110 ;;
	*) return 1 ;;
	esac
}

this_machine() {
	local os cpu
	case "$(uname -s)" in
	MINGW* | MSYS* | CYGWIN*) os=win ;;
	Darwin) os=mac ;;
	Linux) if ldd --version 2>&1 | grep -qi musl; then os=linux-musl; else os=linux; fi ;;
	*) os=$(uname -s) ;;
	esac
	case "$(uname -m)" in
	x86_64 | amd64) cpu=x64 ;;
	arm64 | aarch64) cpu=arm64 ;;
	*) cpu=$(uname -m) ;;
	esac
	echo "$os-$cpu"
}

dir=${1:-target/release}
platform=${2:-$(this_machine)}
sum=$(sum_of "$platform") || {
	echo "error: no pdfium for $platform" >&2
	exit 1
}
case "$platform" in
win-*) lib=bin/pdfium.dll ;;
mac-*) lib=lib/libpdfium.dylib ;;
*) lib=lib/libpdfium.so ;;
esac

mkdir -p "$dir"
dir=$(cd "$dir" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# (tar takes the colon of a path such as C:/ for a machine's name: it works in the directory)
cd "$tmp"
curl -fsSL --retry 3 -o pdfium.tgz \
	"https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/$VERSION/pdfium-$platform.tgz"
if command -v sha256sum >/dev/null; then
	got=$(sha256sum pdfium.tgz)
else
	got=$(shasum -a 256 pdfium.tgz)
fi
if [ "${got%% *}" != "$sum" ]; then
	echo "error: the archive has another SHA-256 than expected: ${got%% *}" >&2
	exit 1
fi
tar -xzf pdfium.tgz
cp "$lib" "$dir/"
rm -rf "$dir/pdfium-licenses"
cp -R licenses "$dir/pdfium-licenses"
cp LICENSE "$dir/pdfium-licenses/pdfium-binaries.txt"
echo "pdfium $VERSION ($platform): $dir/${lib##*/}"
