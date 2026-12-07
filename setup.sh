#!/bin/bash
# vLLM PR #70942 validation env setup (sh-02, runs on a master with external net).
# Downloads: artifacts branch (github), rust 1.95.0 toolchain (rsproxy),
# cargo deps (rsproxy + github git deps), ssl debs. Everything lands on
# /ygr-sc/v70942 for the offline build on the runner pod.
# No `set -e`: every step reports its rc to /dev/termination-log (L-0409).
set -u
R=/ygr-sc/v70942
TL=/dev/termination-log
say(){ echo "$1" >> $TL; }
say "setup start $(date -Is)"
mkdir -p $R

# Queue courtesy probe (report only; build cmd is dropped later).
{
  echo "== sp16 queue at $(date -Is):"
  ls -la /ygr-sc/sp16/queue/ 2>&1 | tail -5
  echo "== heartbeat: $(cat /ygr-sc/sp16/heartbeat 2>/dev/null)"
} > $R/sp16-probe.txt 2>&1
say "queue_files=$(ls /ygr-sc/sp16/queue/ 2>/dev/null | wc -l)"

for t in git curl tar python3 apt-get; do
  command -v $t >/dev/null 2>&1 || say "MISSING_TOOL:$t"
done

# 1) Artifacts from the ferry branch.
if [ ! -f $R/artifacts/rust-src.tar.gz ]; then
  rm -rf $R/artifacts
  mkdir -p $R/artifacts
  cd $R/artifacts
  if command -v git >/dev/null 2>&1; then
    git clone --depth 1 -b pr70942-artifacts https://github.com/grYe99/vllm.git repo >> $R/setup.log 2>&1
    say "clone_rc=$?"
    if [ -d repo ]; then cp repo/rust-src.tar.gz repo/patch.diff repo/patched-files.tar.gz repo/podcmd.sh . 2>>$R/setup.log; fi
  else
    python3 - >> $R/setup.log 2>&1 <<'PY'
import urllib.request, tarfile, os
urllib.request.urlretrieve("https://codeload.github.com/grYe99/vllm/tar.gz/refs/heads/pr70942-artifacts", "art.tgz")
t = tarfile.open("art.tgz"); t.extractall("."); t.close()
PY
    say "codeload_rc=$?"
    cp grYe99-vllm-pr70942-artifacts/rust-src.tar.gz grYe99-vllm-pr70942-artifacts/patch.diff \
       grYe99-vllm-pr70942-artifacts/patched-files.tar.gz grYe99-vllm-pr70942-artifacts/podcmd.sh . 2>>$R/setup.log
  fi
  rm -rf repo grYe99-vllm-pr70942-artifacts art.tgz
  say "artifacts=$(ls | tr '\n' ' ')"
fi

# 2) Rust 1.95.0 via rsproxy rustup; CARGO_HOME/RUSTUP_HOME on NFS so the
#    pod reuses them (same x86_64 arch).
export CARGO_HOME=$R/cargo-home RUSTUP_HOME=$R/rustup-home
if [ ! -x $CARGO_HOME/bin/cargo ]; then
  cd $R
  export RUSTUP_DIST_SERVER=https://rsproxy.cn/rust-static RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
  curl -sSf https://rsproxy.cn/rustup/rustup-init.sh -o ri.sh 2>>$R/setup.log \
    || python3 -c "import urllib.request;urllib.request.urlretrieve('https://rsproxy.cn/rustup/rustup-init.sh','ri.sh')" >> $R/setup.log 2>&1
  sh ri.sh -y --no-modify-path --default-toolchain 1.95.0 --profile minimal >> $R/rustup.log 2>&1
  say "rustup_rc=$?"
fi
export PATH=$CARGO_HOME/bin:$PATH
say "rustc=$(rustc --version 2>&1 | head -1)"

# 3) rsproxy registry mirror + git-fetch-with-cli.
mkdir -p $CARGO_HOME
cat > $CARGO_HOME/config.toml <<'EOF'
[source.crates-io]
replace-with = 'rsproxy-sparse'
[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"
[net]
git-fetch-with-cli = true
EOF

# 4) Source + cargo fetch (populates NFS CARGO_HOME for the offline pod build).
if [ ! -d $R/src/rust ]; then
  mkdir -p $R/src
  tar xzf $R/artifacts/rust-src.tar.gz -C $R/src >> $R/setup.log 2>&1
  say "untar_rc=$?"
fi
cd $R/src/rust
cargo fetch --locked >> $R/fetch.log 2>&1
say "fetch_rc=$? fetched_kb=$(du -sk $CARGO_HOME 2>/dev/null | cut -f1)"
tail -2 $R/fetch.log >> $TL 2>/dev/null

# 5) Debs for the pod (same image => same distro): pkg-config + libssl-dev.
mkdir -p $R/debs
cd $R/debs
(apt-get update >> $R/apt.log 2>&1; apt-get download pkg-config libssl-dev >> $R/apt.log 2>&1)
say "debs_rc=$? files=$(ls *.deb 2>/dev/null | tr '\n' ' ')"

chmod -R a+rwX $R
say "setup done $(date -Is) size=$(du -sh $R 2>/dev/null | cut -f1)"
