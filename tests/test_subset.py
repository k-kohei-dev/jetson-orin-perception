"""The committed COCO subset list is a fixed, valid evaluation input."""

from pathlib import Path

from eval_coco import read_subset

SUBSET = Path(__file__).resolve().parent.parent / "data" / "coco_val2017_subset500.txt"


def test_subset_has_500_unique_sorted_ids():
    ids = read_subset(SUBSET)

    assert len(ids) == 500
    assert len(set(ids)) == 500
    assert ids == sorted(ids)
    assert all(i > 0 for i in ids)


def test_read_subset_skips_comments_and_blank_lines(tmp_path):
    f = tmp_path / "ids.txt"
    f.write_text("# header\n139\n\n  285 \n# note\n632\n")

    assert read_subset(f) == [139, 285, 632]
