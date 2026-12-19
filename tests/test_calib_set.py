"""Experiment 001, validity criterion 2: calibration and evaluation images do not overlap."""

from pathlib import Path

from eval_coco import read_subset
from make_calib_set import DEFAULT_LIST, VAL_IDS, read_ids, sample_ids

DATA = Path(__file__).resolve().parent.parent / "data"


class TestSC001CalibrationSetIsDisjointFromEvaluation:
    def test_given_committed_lists_when_compared_then_no_calibration_id_is_a_val2017_id(self):
        calib, val = read_ids(DEFAULT_LIST), read_ids(VAL_IDS)

        assert len(val) == 5000 and len(set(val)) == 5000
        assert set(calib).isdisjoint(val)

    def test_given_committed_lists_when_compared_then_no_calibration_id_is_in_the_500_subset(self):
        calib = read_ids(DEFAULT_LIST)
        subset = read_subset(DATA / "coco_val2017_subset500.txt")

        assert set(subset) <= set(read_ids(VAL_IDS))  # the subset is part of val2017
        assert set(calib).isdisjoint(subset)


class TestSC002CalibrationListIsFixed:
    def test_given_committed_list_then_it_has_512_unique_sorted_ids(self):
        ids = read_ids(DEFAULT_LIST)

        assert len(ids) == 512
        assert len(set(ids)) == 512
        assert ids == sorted(ids)

    def test_given_same_seed_when_sampling_twice_then_ids_are_identical(self):
        pool = list(range(1, 10_000))

        assert sample_ids(pool, 512, 0) == sample_ids(list(reversed(pool)), 512, 0)
        assert sample_ids(pool, 512, 0) != sample_ids(pool, 512, 1)
