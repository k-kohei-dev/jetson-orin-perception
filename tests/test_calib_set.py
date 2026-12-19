"""Experiment 001, validity criterion 2: calibration and evaluation images do not overlap."""

from pathlib import Path

import pytest

from eval_coco import read_subset
from make_calib_set import DEFAULT_LIST, VAL_IDS, list_for_seed, read_ids, sample_ids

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


class TestSC004OtherSeedsAreDisjointFromEvaluation:
    """Experiment 002, validity criterion 4: seed 1 and 2 calibration images are not val2017 images."""

    @pytest.mark.parametrize("seed", [1, 2])
    def test_given_seed_list_when_compared_then_no_id_is_a_val2017_id(self, seed):
        ids = read_ids(list_for_seed(seed))

        assert len(ids) == 512 and len(set(ids)) == 512 and ids == sorted(ids)
        assert set(ids).isdisjoint(read_ids(VAL_IDS))

    @pytest.mark.parametrize("seed", [1, 2])
    def test_given_seed_list_then_header_records_its_seed_and_it_differs_from_seed_0(self, seed):
        path = list_for_seed(seed)

        assert f"random.Random({seed})" in path.read_text().splitlines()[0]
        assert read_ids(path) != read_ids(list_for_seed(0))

    def test_given_seed_0_then_the_experiment_001_list_is_used(self):
        assert list_for_seed(0) == DEFAULT_LIST
