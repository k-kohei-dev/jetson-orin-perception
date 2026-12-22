#!/bin/bash
# Experiment 005: build the FP16 / INT8 engines on the Jetson and measure them.
# Run `sudo jetson_clocks` first; the script aborts if the GPU clock is not fixed.
#
#   MODELS=/path/to/onnx VENV=/path/to/venv bash scripts/measure_jetson_int8.sh build
#   MODELS=/path/to/onnx VENV=/path/to/venv bash scripts/measure_jetson_int8.sh measure
set -eo pipefail
: "${MODELS:?directory with yolox_s_op13.onnx and yolox_s_int8_percentile.onnx}"
: "${VENV:?Python venv with requirements-jetson.txt}"
G=/sys/class/devfreq/17000000.gpu
cd "$(dirname "$0")/.."
. "$VENV/bin/activate"
unset PYTHONPATH
O=outputs/exp005
mkdir -p $O/stages $O/clock

check_clock() {
  [ "$(cat $G/min_freq)" = "$(cat $G/max_freq)" ] || { echo "GPU clock not fixed, abort"; exit 1; }
}

build() {  # onnx, output name, precision
  echo "== $(date '+%F %T') build $2"
  python scripts/build_engine.py --onnx "$MODELS/$1" --output "$MODELS/$2.engine" --precision "$3" \
    --layer-info "$O/$2.layers.json" 2>&1 | tail -12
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

ENGINES="op13_fp16 int8_fp32 int8_fp16"

case "$1" in
build)
  build yolox_s_op13.onnx yolox_s_op13_fp16 fp16
  build yolox_s_int8_percentile.onnx yolox_s_int8_fp32 int8
  build yolox_s_int8_percentile.onnx yolox_s_int8_fp16 int8-fp16
  ;;
measure)
  check_clock
  tegrastats --interval 1000 --logfile $O/tegrastats.log & T=$!
  trap 'kill $T' EXIT
  for i in 1 2 3; do for e in $ENGINES; do
    echo "== $(date '+%F %T') eval $e run$i"
    with_clock "J_${e}_run$i" python scripts/eval_coco.py --backend trt --engine "$MODELS/yolox_s_$e.engine" \
      --label "J_${e}_run$i" --out-dir $O
    python -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['metrics'],d['latency'],d['memory'])" "$O/J_${e}_run${i}_report.json"
  done; done
  for i in 1 2 3; do for e in $ENGINES; do
    echo "== $(date '+%F %T') stages $e run$i"
    with_clock "S_${e}_run$i" python scripts/stage_bench.py run --engine "$MODELS/yolox_s_$e.engine" \
      --label "S_${e}_run$i" --out-dir $O/stages
  done; done
  echo "== $(date '+%F %T') done"
  check_clock
  cat $O/clock/*.txt | sort | uniq -c
  ;;
*) echo "usage: $0 build|measure"; exit 2 ;;
esac
