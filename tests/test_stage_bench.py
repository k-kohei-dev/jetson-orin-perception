"""Experiment 003: per-stage timing summary (CPU only)."""

import pytest

from stage_bench import STAGES, summarize_timings


class TestSC003StageSummary:
    def test_given_per_image_stage_times_then_median_and_p99_are_reported_per_stage(self):
        stages = {s: [float(i) for i in range(1, 101)] for s in STAGES}

        out = summarize_timings(stages)

        assert out["infer"]["median_ms"] == pytest.approx(50.5)
        assert out["infer"]["p99_ms"] == pytest.approx(99.01)
        assert out["infer"]["n"] == 100

    def test_given_stage_times_then_total_is_the_per_image_sum_not_the_sum_of_medians(self):
        # image 1 is slow in preprocess only, image 2 in infer only
        stages = {s: [1.0, 1.0, 1.0] for s in STAGES}
        stages["preprocess"] = [10.0, 1.0, 1.0]
        stages["infer"] = [1.0, 10.0, 1.0]

        out = summarize_timings(stages)

        assert out["total"]["median_ms"] == pytest.approx(14.0)  # totals: 14, 14, 5
        assert sum(out[s]["median_ms"] for s in STAGES) == pytest.approx(5.0)
