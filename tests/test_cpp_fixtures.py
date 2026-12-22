"""Experiment 003, condition 5: the C++ unit-test fixtures are the current Python results (CPU only)."""

import platform

import numpy as np

import make_cpp_fixtures as fx
import yolox_common as yc

# np.exp(float32) rounds the last bit differently on the Jetson, which moves decoded box
# coordinates by up to 6e-5 px (experiment 004). Everything else must still be identical.
BOX_ATOL_PX = 1e-3 if platform.machine() == "aarch64" else 0.0


def same_fixture(name, committed, current, box_atol):
    if committed == current:
        return True
    if box_atol == 0 or not name.startswith("postprocess_"):
        return False
    a, b = committed.splitlines(), current.splitlines()
    first_det = int(a[0]) + 2  # candidate count, candidates, detection count, detections
    if len(a) != len(b) or a[:first_det] != b[:first_det]:
        return False
    da, db = (np.array([line.split() for line in x[first_det:]], np.float64) for x in (a, b))
    return np.array_equal(da[:, 4:], db[:, 4:]) and bool(np.all(np.abs(da[:, :4] - db[:, :4]) <= box_atol))


class TestSC005CppFixturesMatchPython:
    def test_given_committed_fixtures_when_regenerated_from_python_then_they_are_identical(self):
        stale = [name for name, text in fx.fixtures().items() if not same_fixture(name, (fx.FIXTURES / name).read_text(), text, BOX_ATOL_PX)]

        assert stale == []

    def test_given_box_tolerance_then_only_small_box_differences_are_accepted(self):
        name = "postprocess_few_candidates.txt"
        text = (fx.FIXTURES / name).read_text()
        head, last = text.rstrip("\n").rsplit("\n", 1)

        def edited(col, delta):
            cols = last.split()
            cols[col] = repr(float(cols[col]) + delta)
            return head + "\n" + " ".join(cols) + "\n"

        assert same_fixture(name, text, edited(0, 5e-4), 1e-3)
        assert not same_fixture(name, text, edited(0, 5e-4), 0.0)
        assert not same_fixture(name, text, edited(0, 2e-3), 1e-3)
        assert not same_fixture(name, text, edited(4, 1e-6), 1e-3)  # score
        assert not same_fixture(name, text, head + "\n", 1e-3)  # missing detection

    def test_given_postprocess_fixtures_then_they_cover_both_batched_nms_paths_and_suppress_boxes(self):
        passing = {}
        for name, n, seed in fx.POSTPROCESS_CASES:
            rows = fx.candidates(n, seed)
            scores = np.array([r[5] * r[7] for r in rows], np.float32)
            passing[name] = int((scores >= np.float32(0.01)).sum())
            kept = len(yc.eval_postprocess(fx.raw_from_candidates(rows)))
            assert kept < passing[name] * 0.9  # NMS removes a meaningful share

        assert passing["few_candidates"] <= 1000 < passing["many_candidates"]
