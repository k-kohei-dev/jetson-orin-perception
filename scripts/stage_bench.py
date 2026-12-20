"""Per-stage latency of the YOLOX-S TensorRT pipeline, Python vs C++ (experiment 003).

Stages per image (image decoding is excluded; images are read before timing):
  preprocess   letterbox + HWC->CHW + float (yolox_common.preprocess)
  h2d          host -> device copy of the input (+ stream sync)
  infer        execute_async_v3 (+ stream sync)
  d2h          device -> host copy of the output (+ stream sync)
  postprocess  decode + confidence filter + class-aware NMS (yolox_common.eval_postprocess)

The C++ runner (cpp/trt_runner) writes the same timing and detection JSON
files, so both are scored and summarized here.

  python scripts/stage_bench.py manifest --out outputs/stages/manifest.txt
  python scripts/stage_bench.py run --engine yolox_s_fp16.engine --label P_run1
  cpp/trt_runner/build/trt_runner --engine ... --manifest ... --out-dir outputs/stages --label C_run1
  python scripts/stage_bench.py score --label C_run1
  python scripts/stage_bench.py summary --labels P_run1 C_run1 ...
  python scripts/stage_bench.py dump-raw --engine ... --out-dir outputs/stages/raw
  python scripts/stage_bench.py compare-raw --dir outputs/stages/raw
"""

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np

import yolox_common as yc
from eval_coco import coco_metrics, read_subset

REPO = Path(__file__).resolve().parent.parent
STAGES = ["preprocess", "h2d", "infer", "d2h", "postprocess"]
DEFAULT_SUBSET = REPO / "data" / "coco_val2017_subset500.txt"
DEFAULT_OUT = REPO / "outputs" / "stages"
COCO_ROOT = REPO / "datasets" / "coco"


def stage_stats(samples_ms):
    a = np.asarray(samples_ms, dtype=np.float64)
    return {"median_ms": round(float(np.median(a)), 4), "p99_ms": round(float(np.percentile(a, 99)), 4),
            "mean_ms": round(float(a.mean()), 4), "n": int(a.size)}


def summarize_timings(stages):
    """Per-stage stats plus the per-image total (sum of the five stages)."""
    out = {s: stage_stats(stages[s]) for s in STAGES}
    total = np.sum([np.asarray(stages[s], np.float64) for s in STAGES], axis=0)
    out["total"] = stage_stats(total)
    return out


def load_gt(coco_root):
    from pycocotools.coco import COCO

    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(coco_root / "annotations" / "instances_val2017.json"))


def image_list(coco_gt, subset, coco_root):
    ids = read_subset(subset)
    return [(i, coco_root / "val2017" / coco_gt.imgs[i]["file_name"]) for i in ids]


def cmd_manifest(args):
    gt = load_gt(args.coco_root)
    lines = ["# experiment 003 image manifest: <coco image id> <path>",
             "categories " + " ".join(map(str, sorted(gt.getCatIds())))]
    lines += [f"{i} {p}" for i, p in image_list(gt, args.subset, args.coco_root)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} ({len(lines) - 2} images)")


def cmd_run(args):
    from runners import TrtRunner

    gt = load_gt(args.coco_root)
    class_ids = sorted(gt.getCatIds())
    items = image_list(gt, args.subset, args.coco_root)
    images = [(i, cv2.imread(str(p))) for i, p in items]
    if any(img is None for _, img in images):
        raise SystemExit("cannot read some images")
    runner = TrtRunner(args.engine)

    def one(img):
        t0 = time.perf_counter()
        blob, ratio = yc.preprocess(img)
        t1 = time.perf_counter()
        runner.upload(blob)
        t2 = time.perf_counter()
        runner.execute()
        t3 = time.perf_counter()
        raw = runner.download()
        t4 = time.perf_counter()
        dets = yc.eval_postprocess(raw, args.conf, args.nms)
        t5 = time.perf_counter()
        return dets, ratio, [(b - a) * 1e3 for a, b in zip((t0, t1, t2, t3, t4), (t1, t2, t3, t4, t5))]

    for _, img in images[: args.warmup]:
        one(img)
    stages = {s: [] for s in STAGES}
    results = []
    for img_id, img in images:
        dets, ratio, ms = one(img)
        for s, v in zip(STAGES, ms):
            stages[s].append(v)
        results.extend(yc.to_coco(dets, ratio, img_id, class_ids))
    runner.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.label}_detections.json").write_text(json.dumps(results))
    timing = {"label": args.label, "impl": "python", "engine": args.engine.name, "warmup": args.warmup,
              "num_images": len(images), "stages": stages}
    (args.out_dir / f"{args.label}_timings.json").write_text(json.dumps(timing))
    score(args.label, args.out_dir, gt, [i for i, _ in items])


def score(label, out_dir, gt, img_ids):
    timing = json.loads((out_dir / f"{label}_timings.json").read_text())
    results = json.loads((out_dir / f"{label}_detections.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        metrics = coco_metrics(gt, results, img_ids)
    report = {"label": label, "impl": timing["impl"], "engine": timing.get("engine"),
              "num_images": timing["num_images"], "warmup": timing["warmup"],
              "num_detections": len(results), "metrics": metrics, "stages": summarize_timings(timing["stages"])}
    (out_dir / f"{label}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("label", "num_detections", "metrics")}))
    print("  " + "  ".join(f"{s} {report['stages'][s]['median_ms']:.3f}/{report['stages'][s]['p99_ms']:.3f}"
                           for s in STAGES + ["total"]))
    return report


def cmd_score(args):
    gt = load_gt(args.coco_root)
    score(args.label, args.out_dir, gt, read_subset(args.subset))


def cmd_summary(args):
    rows = [json.loads((args.out_dir / f"{l}_report.json").read_text()) for l in args.labels]
    print("label  mAP  " + "  ".join(f"{s}(med/p99)" for s in STAGES + ["total"]))
    for r in rows:
        print(r["label"], f"{r['metrics']['mAP'] * 100:.2f}",
              "  ".join(f"{r['stages'][s]['median_ms']:.3f}/{r['stages'][s]['p99_ms']:.3f}" for s in STAGES + ["total"]))


def cmd_dump_raw(args):
    """Write Python-preprocessed inputs and the Python TensorRT outputs as raw float32 files."""
    from runners import TrtRunner

    gt = load_gt(args.coco_root)
    items = image_list(gt, args.subset, args.coco_root)[: args.limit]
    runner = TrtRunner(args.engine)
    for d in ("input", "py_output", "py_preprocess"):
        (args.out_dir / d).mkdir(parents=True, exist_ok=True)
    lines = []
    for img_id, path in items:
        blob, _ = yc.preprocess(cv2.imread(str(path)))
        runner.upload(blob)
        runner.execute()
        out = runner.download()
        name = f"{img_id:012d}.bin"
        blob.tofile(args.out_dir / "input" / name)
        out.astype(np.float32).tofile(args.out_dir / "py_output" / name)
        lines.append(f"{img_id} {path}")
    runner.close()
    (args.out_dir / "list.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(items)} inputs/outputs to {args.out_dir}")


def max_abs_diff(dir_a, dir_b, names):
    worst, where = 0.0, None
    for n in names:
        a = np.fromfile(dir_a / n, np.float32)
        b = np.fromfile(dir_b / n, np.float32)
        if a.shape != b.shape:
            raise SystemExit(f"size mismatch for {n}: {a.shape} vs {b.shape}")
        d = float(np.max(np.abs(a.astype(np.float64) - b)))
        if d > worst:
            worst, where = d, n
    return worst, where


def cmd_compare_raw(args):
    names = sorted(p.name for p in (args.dir / "py_output").glob("*.bin"))
    res = {"images": len(names)}
    res["output_max_abs_diff"], res["output_worst_image"] = max_abs_diff(args.dir / "py_output", args.dir / "cpp_output", names)
    if (args.dir / "cpp_preprocess").is_dir():
        diffs = []
        for n in names:
            a = np.fromfile(args.dir / "input" / n, np.float32)
            b = np.fromfile(args.dir / "cpp_preprocess" / n, np.float32)
            diffs.append((int(np.count_nonzero(a != b)), float(np.max(np.abs(a - b))), n))
        res["preprocess_images_differing"] = sum(1 for c, _, _ in diffs if c)
        res["preprocess_values_differing"] = sum(c for c, _, _ in diffs)
        res["preprocess_max_abs_diff"] = max(d for _, d, _ in diffs)
    print(json.dumps(res, indent=2))
    (args.dir / "compare.json").write_text(json.dumps(res, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coco-root", type=Path, default=COCO_ROOT)
    p.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest")
    m.add_argument("--out", type=Path, default=DEFAULT_OUT / "manifest.txt")

    r = sub.add_parser("run")
    r.add_argument("--engine", type=Path, required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    r.add_argument("--warmup", type=int, default=20)
    r.add_argument("--conf", type=float, default=0.01)
    r.add_argument("--nms", type=float, default=0.65)

    s = sub.add_parser("score")
    s.add_argument("--label", required=True)
    s.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)

    sm = sub.add_parser("summary")
    sm.add_argument("--labels", nargs="+", required=True)
    sm.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)

    d = sub.add_parser("dump-raw")
    d.add_argument("--engine", type=Path, required=True)
    d.add_argument("--out-dir", type=Path, default=DEFAULT_OUT / "raw")
    d.add_argument("--limit", type=int)

    c = sub.add_parser("compare-raw")
    c.add_argument("--dir", type=Path, default=DEFAULT_OUT / "raw")

    args = p.parse_args()
    {"manifest": cmd_manifest, "run": cmd_run, "score": cmd_score, "summary": cmd_summary,
     "dump-raw": cmd_dump_raw, "compare-raw": cmd_compare_raw}[args.cmd](args)


if __name__ == "__main__":
    main()
