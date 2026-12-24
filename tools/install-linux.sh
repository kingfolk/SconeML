#!/usr/bin/env bash
set -euo pipefail
# Installs what a build from the sources needs on Ubuntu 24.04: LLVM and MLIR 22 from
# apt.llvm.org, build tools and the solver z3. It changes the system with sudo.
# OCaml is separate: any opam switch with OCaml 5.4 or later, dune and ppxlib.
task_llvm=22
task_z3=4.16.0.0
task_fingerprint=6084F3CF814B57C1CF12EFD515CF4D18AF4F7421
. /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 ]]; then
  printf 'tools/install-linux.sh supports Ubuntu 24.04, not %s\n' "$PRETTY_NAME" >&2
  exit 2
fi
task_folder="$(mktemp -d)"
trap 'rm -rf "$task_folder"' EXIT
curl -fsSL --retry 5 https://apt.llvm.org/llvm-snapshot.gpg.key -o "$task_folder/key.asc"
if ! gpg --homedir "$task_folder" --show-keys --with-colons "$task_folder/key.asc" |
    grep -q "^fpr:.*:$task_fingerprint:"; then
  printf 'apt.llvm.org has another key than expected\n' >&2
  exit 1
fi
sudo install -m 644 "$task_folder/key.asc" /etc/apt/keyrings/llvm.asc
printf 'deb [signed-by=/etc/apt/keyrings/llvm.asc] https://apt.llvm.org/%s/ llvm-toolchain-%s-%s main\n' \
  "$VERSION_CODENAME" "$VERSION_CODENAME" "$task_llvm" |
  sudo tee /etc/apt/sources.list.d/llvm.list >/dev/null
sudo apt-get -o Acquire::Retries=5 update -q
sudo apt-get -o Acquire::Retries=5 install -qy --no-install-recommends \
  "clang-$task_llvm" "lld-$task_llvm" "llvm-$task_llvm-dev" "libmlir-$task_llvm-dev" \
  "mlir-$task_llvm-tools" "libclang-rt-$task_llvm-dev" \
  cmake ninja-build python3 python3-venv libzstd-dev zlib1g-dev libxml2-dev
# The z3 of Ubuntu 24.04 is from 2021 and proves less.
sudo python3 -m venv /opt/sconeml-z3
sudo /opt/sconeml-z3/bin/pip install -q --only-binary :all: "z3-solver==$task_z3"
sudo ln -sf /opt/sconeml-z3/bin/z3 /usr/local/bin/z3
z3 --version
