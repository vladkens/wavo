#!/bin/sh
# Usage: curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/vladkens/wavo/main/scripts/install.sh | sh
#
# Installs wavo from a GitHub release on macOS (Apple Silicon) and Linux (x86_64, aarch64). The
# archive is checked against the SHA-256 that GitHub keeps for every release file, and `wavo` goes
# into /usr/local/bin when this user may write there, else into ~/.local/bin: no sudo. Settings:
#   WAVO_VERSION=v0.6.0    a release other than the latest; `dev` for the build of main
#   WAVO_INSTALL_DIR=DIR   the folder to put wavo into
# Needs curl, tar and sha256sum or shasum.

fail() {
  echo "error: $*" >&2
  exit 1
}

# All in main, so that a download cut off in `curl | sh` runs nothing.
main() {
  set -eu
  repo=vladkens/wavo

  os=$(uname -s) arch=$(uname -m)
  # A shell under Rosetta says x86_64 on Apple Silicon, where the arm64 build runs natively.
  if [ "$os" = Darwin ] && [ "$(sysctl -n sysctl.proc_translated 2> /dev/null)" = 1 ]; then
    arch=arm64
  fi
  case $os-$arch in
    Darwin-arm64) target=aarch64-apple-darwin ;;
    Linux-x86_64) target=x86_64-unknown-linux-gnu ;;
    Linux-aarch64) target=aarch64-unknown-linux-gnu ;;
    MINGW* | MSYS* | CYGWIN*) fail "on Windows, take the zip of https://github.com/$repo/releases" ;;
    *) fail "no wavo build for $os on $arch, only for Apple Silicon and x86_64 or aarch64 Linux" ;;
  esac

  version=${WAVO_VERSION:-latest}
  case $version in
    *[!A-Za-z0-9._-]*) fail "WAVO_VERSION=$version isn't a release tag, as v0.6.0 or dev" ;;
    latest) release=latest ;;
    v* | dev) release=tags/$version ;;
    *) release=tags/v$version ;;
  esac

  if command -v sha256sum > /dev/null; then
    sha256() { sha256sum "$1"; }
  elif command -v shasum > /dev/null; then
    sha256() { shasum -a 256 "$1"; }
  else
    fail "no sha256sum or shasum to check the download with"
  fi

  tmp=$(mktemp -d) part=
  trap 'rm -rf "$tmp" ${part:+"$part"}' EXIT
  # dash runs no EXIT trap on a signal it doesn't trap.
  trap 'exit 130' INT
  trap 'exit 129' HUP
  trap 'exit 143' TERM

  # The tag and the archive's SHA-256 from GitHub's API, split at commas into a field a line, as
  # the JSON may come indented or not.
  curl --proto '=https' --tlsv1.2 -fsSL "https://api.github.com/repos/$repo/releases/$release" \
    -o "$tmp/release.json" || fail "can't get the $version release from api.github.com"
  tr ',' '\n' < "$tmp/release.json" > "$tmp/fields"
  value() { sed -n "s/^ *\"$1\": *\"\([^\"]*\)\".*/\1/p"; }
  tag=$(value tag_name < "$tmp/fields" | head -n 1)
  case $tag in
    *[!A-Za-z0-9._-]*) fail "the $version release has a tag unfit for a URL: $tag" ;;
  esac
  asset=wavo-$tag-$target.tar.gz
  # The asset's own digest is the first one after its name.
  sum=$(sed -n "/^ *\"name\": *\"$asset\"/,/^ *\"digest\":/p" "$tmp/fields" | value digest)
  sum=${sum#sha256:}
  [ -n "$tag" ] && [ -n "$sum" ] || fail "the $version release has no $asset with a checksum"

  url=https://github.com/$repo/releases/download/$tag/$asset
  echo "Downloading $url"
  curl --proto '=https' --tlsv1.2 -fL --progress-bar "$url" -o "$tmp/$asset"
  got=$(sha256 "$tmp/$asset")
  got=${got%% *}
  [ "$got" = "$sum" ] || fail "$asset has SHA-256 $got, but the release says $sum"
  # Not as the archive's owner, which root's tar would take, and a user namespace may lack.
  tar -xzf "$tmp/$asset" -C "$tmp" --no-same-owner wavo

  if ! installed=$("$tmp/wavo" --version < /dev/null 2>&1); then
    echo "$installed" >&2
    [ "$os" = Linux ] && fail "wavo $tag doesn't run here: it needs glibc 2.28 or newer," \
      "or a temp folder without noexec (set TMPDIR)"
    fail "wavo $tag doesn't run here"
  fi

  dir=${WAVO_INSTALL_DIR:-}
  if [ -z "$dir" ]; then
    if [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then
      dir=/usr/local/bin
    else
      dir=${HOME:?set HOME or WAVO_INSTALL_DIR}/.local/bin
    fi
  fi
  mkdir -p -- "$dir"
  dir=$(CDPATH='' cd -- "$dir" && pwd)
  [ -w "$dir" ] || fail "can't write to $dir: set WAVO_INSTALL_DIR to another folder"
  [ ! -d "$dir/wavo" ] || fail "$dir/wavo is a folder: remove it or set WAVO_INSTALL_DIR"
  # A new name, as a fixed one may be a symlink, and a rename, so a running wavo keeps its file.
  part=$(mktemp "$dir/.wavo.XXXXXX")
  cp "$tmp/wavo" "$part"
  chmod 755 "$part"
  mv -f "$part" "$dir/wavo"
  echo "Installed $installed to $dir/wavo"

  case :$PATH: in
    *:"$dir":*) ;;
    *) echo "$dir isn't on your PATH: add export PATH=\"$dir:\$PATH\" to your shell's profile" ;;
  esac
  found=$(command -v wavo || true)
  if [ -n "$found" ] && [ "$found" != "$dir/wavo" ]; then
    echo "warning: wavo on your PATH is $found, not this one"
  fi

  # wavo opens the Vulkan loader at run time for the GPU, and runs on the CPU without it.
  if [ "$os" = Linux ]; then
    vulkan=
    for f in /usr/lib/libvulkan.so.1 /usr/lib64/libvulkan.so.1 /usr/lib/*/libvulkan.so.1 \
      /lib/*/libvulkan.so.1 /usr/local/lib/libvulkan.so.1; do
      if [ -e "$f" ]; then
        vulkan=$f
      fi
    done
    if [ -z "$vulkan" ]; then
      echo "warning: no Vulkan loader (libvulkan.so.1), so wavo runs on the CPU; for the GPU, install"
      echo "it with your GPU's Vulkan driver, as in: sudo apt install libvulkan1 mesa-vulkan-drivers"
    fi
  fi

  echo
  echo "Next:"
  echo "  wavo pull parakeet-ultra   # download the default model"
  echo "  wavo run talk.m4a          # transcribe a recording"
  echo "  wavo --help"
}

main "$@"
