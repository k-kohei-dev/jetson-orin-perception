"""Experiment 003, condition 5: the C++ unit-test fixtures are the current Python results (CPU only)."""

import numpy as np

import make_cpp_fixtures as fx
import yolox_common as yc


class TestSC005CppFixturesMatchPython:
    def test_given_committed_fixtures_when_regenerated_from_python_then_they_are_identical(self):
        stale = [name for name, text in fx.fixtures().items() if (fx.FIXTURES / name).read_text() != text]

        assert stale == []

    def test_given_postprocess_fixtures_then_they_cover_both_batched_nms_paths_and_suppress_boxes(self):
        passing = {}
        for name, n, seed in fx.POSTPROCESS_CASES:
            rows = fx.candidates(n, seed)
            scores = np.array([r[5] * r[7] for r in rows], np.float32)
            passing[name] = int((scores >= np.float32(0.01)).sum())
            kept = len(yc.eval_postprocess(fx.raw_from_candidates(rows)))
            assert kept < passing[name] * 0.9  # NMS removes a meaningful share

        assert passing["few_candidates"] <= 1000 < passing["many_candidates"]
