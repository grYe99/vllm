#!/bin/bash
# vLLM PR #70942 baseline + patched test run (executed by the sp16 queue
# runner in the test-ygr main container). All results -> /ygr-sc/v70942/results.
set -u
R=/ygr-sc/v70942
RS=$R/results
mkdir -p $RS
{
  echo "=== probe $(date -Is) ==="
  echo "nproc=$(nproc)"
  df -h /dev/shm /tmp / | sed -n '1,4p'
  echo "pkg-config=$(command -v pkg-config || echo none)"
  echo "ssl.h=$(ls /usr/include/openssl/ssl.h 2>&1)"
  free -g | sed -n '1,2p'
} > $RS/probe.txt 2>&1

# SSL dev deps if the image lacks them (debs prepared by the setup job).
if ! command -v pkg-config >/dev/null 2>&1 || [ ! -f /usr/include/openssl/ssl.h ]; then
  dpkg -i $R/debs/*.deb > $RS/dpkg.log 2>&1 || true
fi

export CARGO_HOME=$R/cargo-home RUSTUP_HOME=$R/rustup-home
export PATH=$CARGO_HOME/bin:$PATH
rustc --version > $RS/versions.txt 2>&1

WORK=/tmp/v70942
mkdir -p $WORK
cd $WORK
rm -rf rust target
tar xzf $R/artifacts/rust-src.tar.gz

# Build on local disk when it has room; NFS otherwise (slower but works).
FREE_KB=$(df -k /tmp | awk 'NR==2{print $4}')
if [ "${FREE_KB:-0}" -gt 15000000 ]; then TGT=$WORK/target; else TGT=$R/target-nfs; fi
echo "target_dir=$TGT" >> $RS/versions.txt
export CARGO_TARGET_DIR=$TGT

# Limit test parallelism when /dev/shm is small (each shm test allocates
# 16 MiB segments; the author's env had a large /dev/shm).
SHM_KB=$(df -k /dev/shm | awk 'NR==2{print $2}')
if [ "${SHM_KB:-0}" -lt 2000000 ]; then TT="--test-threads=2"; else TT=""; fi
echo "shm_kb=$SHM_KB test_threads_flag=$TT" >> $RS/versions.txt

cd rust
echo "=== baseline start $(date -Is)" >> $RS/status.txt
cargo test -p vllm-chat -p vllm-mm-cache -p vllm-shm-object-storage -p vllm-server \
  --lib --offline --no-fail-fast -j 32 -- $TT > $RS/baseline.log 2>&1
echo "BASELINE_EXIT=$? $(date -Is)" >> $RS/status.txt
grep -E "^test result" $RS/baseline.log >> $RS/status.txt

# Patch overlay + patched run (all four crates again).
tar xzf $R/artifacts/patched-files.tar.gz -C $WORK
echo "=== patched start $(date -Is)" >> $RS/status.txt
cargo test -p vllm-chat -p vllm-mm-cache -p vllm-shm-object-storage -p vllm-server \
  --lib --offline --no-fail-fast -j 32 -- $TT > $RS/patched.log 2>&1
echo "PATCHED_EXIT=$? $(date -Is)" >> $RS/status.txt
grep -E "^test result" $RS/patched.log >> $RS/status.txt
grep -E "eviction_between_probe_and_lookup|FAILED|panicked" $RS/patched.log | head -20 >> $RS/status.txt

echo "=== done $(date -Is)" >> $RS/status.txt
tail -40 $RS/status.txt
