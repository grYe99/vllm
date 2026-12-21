#!/bin/bash
# Reproducible 3-round alternating AB/BA/AB Online Serving benchmark for PR #46.
#
# Preferred mode (two separate environments / checkouts):
#   BASE_VLLM_BIN=/path/to/base-venv/bin/vllm \
#   HEAD_VLLM_BIN=/path/to/head-venv/bin/vllm \
#   MODEL=/qwen3-vl-8b bash run_serve_ab.sh
#
# Single-container overlay mode (requires an environment that has
# vllm.kernels.triton.fused_vit_rope.fused_vit_neox_rope installed while
# keeping the pre-PR Qwen2_5_VisionAttention.forward unpatched):
#   USE_OVERLAY_HOOK=1 MODEL=/qwen3-vl-8b bash run_serve_ab.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
MODEL="${MODEL:-/qwen3-vl-8b}"
PORT="${PORT:-8146}"
BASE_VLLM_BIN="${BASE_VLLM_BIN:-vllm}"
HEAD_VLLM_BIN="${HEAD_VLLM_BIN:-vllm}"
USE_OVERLAY_HOOK="${USE_OVERLAY_HOOK:-0}"
OUT_CSV="${OUT_CSV:-/tmp/task5_serve_results.csv}"

if [[ "$USE_OVERLAY_HOOK" != "1" && "$BASE_VLLM_BIN" == "$HEAD_VLLM_BIN" ]]; then
    echo "ERROR: BASE_VLLM_BIN and HEAD_VLLM_BIN are identical ('$BASE_VLLM_BIN') with USE_OVERLAY_HOOK!=1 (would run an A/A test)." >&2
    echo "Specify distinct BASE_VLLM_BIN and HEAD_VLLM_BIN, or enable USE_OVERLAY_HOOK=1." >&2
    exit 1
fi

echo "round,version,req_s,out_tok_s,mean_ttft,p99_ttft,p99_itl" > "$OUT_CSV"

echo "=== GPU state before benchmark ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader

cleanup() {
    if [ -n "${SRV_PID:-}" ]; then kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT

run_one() {
    local round="$1"
    local version="$2"
    local fused="$3"
    local log="/tmp/vllm_task5_r${round}_${version}.log"
    local bout="/tmp/bench_task5_r${round}_${version}.txt"

    echo "=== Round ${round} | ${version} (fused=${fused}) ==="
    local vllm_bin="$BASE_VLLM_BIN"
    if [ "$fused" = "1" ]; then
        vllm_bin="$HEAD_VLLM_BIN"
    fi

    if [ "$fused" = "1" ] && [ "$USE_OVERLAY_HOOK" = "1" ]; then
        PYTHONPATH="${SCRIPT_DIR}/pr46_hook:${PYTHONPATH:-}" VLLM_PR46_FUSED_ROPE=1 \
            "$vllm_bin" serve "$MODEL" \
                --served-model-name Qwen3-VL-8B-Instruct \
                --host 127.0.0.1 --port "$PORT" \
                --max-model-len 8192 \
                --gpu-memory-utilization 0.80 \
                --limit-mm-per-prompt '{"image": 2, "video": 0}' \
                --no-enable-prefix-caching \
                --mm-processor-cache-gb 0 \
                --seed 0 \
                --disable-log-requests \
                > "$log" 2>&1 &
    else
        "$vllm_bin" serve "$MODEL" \
            --served-model-name Qwen3-VL-8B-Instruct \
            --host 127.0.0.1 --port "$PORT" \
            --max-model-len 8192 \
            --gpu-memory-utilization 0.80 \
            --limit-mm-per-prompt '{"image": 2, "video": 0}' \
            --no-enable-prefix-caching \
            --mm-processor-cache-gb 0 \
            --seed 0 \
            --disable-log-requests \
            > "$log" 2>&1 &
    fi
    SRV_PID=$!

    for i in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
            break
        fi
        if ! kill -0 "$SRV_PID" 2>/dev/null; then
            echo "Server crashed! Tail log:"
            tail -n 30 "$log"
            exit 1
        fi
        sleep 2
    done

    if [ "$fused" = "1" ] && [ "$USE_OVERLAY_HOOK" = "1" ]; then
        grep -m 1 "\[PR46\]" "$log" || { echo "ERROR: PR46 hook did not fire!"; exit 1; }
    fi

    "$vllm_bin" bench serve \
        --backend openai-chat \
        --base-url "http://127.0.0.1:${PORT}" \
        --endpoint /v1/chat/completions \
        --model Qwen3-VL-8B-Instruct \
        --tokenizer "$MODEL" \
        --dataset-name random-mm \
        --seed 42 \
        --num-warmups 16 \
        --num-prompts 256 \
        --max-concurrency 32 \
        --random-input-len 64 \
        --random-output-len 64 \
        --random-mm-base-items-per-request 1 \
        --random-mm-limit-mm-per-prompt '{"image": 1}' \
        --random-mm-bucket-config '{(1024, 1024, 1): 1.0}' \
        --ignore-eos \
        > "$bout" 2>&1

    python3 - "$round" "$version" "$bout" "$OUT_CSV" <<'PY'
import re, sys
r, v, p, csv_p = sys.argv[1:]
s = open(p).read()
def grab(pat):
    m = re.search(pat, s)
    return float(m.group(1)) if m else float("nan")
req_s = grab(r"Request throughput \(req/s\):\s+([\d.]+)")
out_tok = grab(r"Output token throughput \(tok/s\):\s+([\d.]+)")
m_ttft = grab(r"Mean TTFT \(ms\):\s+([\d.]+)")
p99_ttft = grab(r"P99 TTFT \(ms\):\s+([\d.]+)")
p99_itl = grab(r"P99 ITL \(ms\):\s+([\d.]+)")
failed = grab(r"Failed requests:\s+([\d.]+)")
print(f"  R{r} {v:8s}: failed={int(failed)} | req/s={req_s:.2f} | out_tok/s={out_tok:.2f} | mean_ttft={m_ttft:.2f} | p99_ttft={p99_ttft:.2f} | p99_itl={p99_itl:.2f}")
open(csv_p, "a").write(f"{r},{v},{req_s:.2f},{out_tok:.2f},{m_ttft:.2f},{p99_ttft:.2f},{p99_itl:.2f}\n")
PY

    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    sleep 3
}

# Alternating AB / BA / AB to neutralize drift
run_one 1 "baseline" 0
run_one 1 "fused"    1
run_one 2 "fused"    1
run_one 2 "baseline" 0
run_one 3 "baseline" 0
run_one 3 "fused"    1

echo "=== GPU state after benchmark ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader

python3 - "$OUT_CSV" <<'PY'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print("\n| Round | Version | Req/s | Output tok/s | Mean TTFT | P99 TTFT | P99 ITL |")
print("|---:|:---|---:|---:|---:|---:|---:|")
for r in rows:
    print(f"| {r['round']} | {r['version']} | {r['req_s']} | {r['out_tok_s']} | {r['mean_ttft']} | {r['p99_ttft']} | {r['p99_itl']} |")
for ver in ["baseline", "fused"]:
    sub = [r for r in rows if r["version"] == ver]
    med = lambda k: statistics.median(float(x[k]) for x in sub)
    print(f"| Median | {ver} | {med('req_s'):.2f} | {med('out_tok_s'):.2f} | {med('mean_ttft'):.2f} | {med('p99_ttft'):.2f} | {med('p99_itl'):.2f} |")
PY
