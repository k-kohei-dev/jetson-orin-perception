#!/bin/bash
# Experiment 006: Python (P) vs C++ (C) on the Jetson with the same INT8 engine.
# Run `sudo jetson_clocks` first; the script aborts if the GPU clock is not fixed.
#
#   ENGINE=/path/to/yolox_s_int8_fp32.engine VENV=/path/to/venv bash scripts/measure_jetson_cpp.sh build
#   ENGINE=...                               VENV=...           bash scripts/measure_jetson_cpp.sh measure
#   ENGINE=...                               VENV=...           bash scripts/measure_jetson_cpp.sh raw
set -eo pipefail
: "${ENGINE:?TensorRT engine built on this Jetson}"
: "${VENV:?Python venv with requirements-jetson.txt}"
G=/sys/class/devfreq/17000000.gpu
cd "$(dirname "$0")/.."
. "$VENV/bin/activate"
unset PYTHONPATH
O=outputs/exp006
RUNNER=cpp/trt_runner/build/trt_runner
mkdir -p $O/clock

check_clock() {
  [ "$(cat $G/min_freq)" = "$(cat $G/max_freq)" ] || { echo "GPU clock not fixed, abort"; exit 1; }
}

# Record the actual GPU clock (Hz) and the lowest CPU clock (kHz) while a command runs.
with_clock() {  # label, command...
  local label=$1 rc=0; shift
  (while :; do echo "$(cat $G/cur_freq) $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | sort -n | head -1)"
    sleep 0.5; done > "$O/clock/$label.txt") & local s=$!
  "$@" > "$O/$label.log" 2>&1 || rc=$?
  kill $s; wait $s 2>/dev/null || true
  [ $rc = 0 ] || { echo "FAILED $label"; tail -20 "$O/$label.log"; exit 1; }
}

case "$1" in
build)
  cmake -S cpp/trt_runner -B cpp/trt_runner/build -DCMAKE_BUILD_TYPE=Release
  cmake --build cpp/trt_runner/build -j4
  ctest --test-dir cpp/trt_runner/build --output-on-failure
  ;;
measure)
  check_clock
  python scripts/stage_bench.py manifest --out $O/manifest.txt
  tegrastats --interval 1000 --logfile $O/tegrastats.log & T=$!
  trap 'kill $T' EXIT
  for i in 1 2 3; do
    echo "== $(date '+%F %T') run$i"
    with_clock "P_run$i" python scripts/stage_bench.py run --engine "$ENGINE" --label "P_run$i" --out-dir $O
    with_clock "C_run$i" $RUNNER --engine "$ENGINE" --manifest $O/manifest.txt --out-dir $O --label "C_run$i"
    python scripts/stage_bench.py score --label "C_run$i" --out-dir $O > "$O/C_run${i}_score.log"
  done
  check_clock
  python scripts/stage_bench.py summary --out-dir $O --labels P_run1 P_run2 P_run3 C_run1 C_run2 C_run3
  cat $O/clock/*.txt | sort | uniq -c
  ;;
raw)  # ~6 GB of float32 dumps
  python scripts/stage_bench.py dump-raw --engine "$ENGINE" --out-dir $O/raw
  $RUNNER --engine "$ENGINE" --raw-dir $O/raw
  python scripts/stage_bench.py compare-raw --dir $O/raw
  ;;
*) echo "usage: $0 build|measure|raw"; exit 2 ;;
esac
