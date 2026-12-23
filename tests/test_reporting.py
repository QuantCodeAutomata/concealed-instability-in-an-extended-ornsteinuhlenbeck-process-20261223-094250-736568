import pytest

from src import reporting


@pytest.mark.parametrize(
    "paper, value, verdict",
    (
        (10.0, 10.9, "reproduced"),
        (10.0, 12.0, "partially reproduced"),
        (10.0, 16.0, "not reproduced"),
        (-15.0, 15.0, "not reproduced"),
        (3.0, float("nan"), "not reproduced"),
    ),
)
def test_numeric_verdict_thresholds(paper, value, verdict):
    assert reporting.numeric_verdict(paper, value) == verdict


def test_numeric_verdict_rejects_zero_reference():
    with pytest.raises(ValueError):
        reporting.numeric_verdict(0.0, 1.0)


def test_save_table_rejects_empty_table(tmp_path):
    with pytest.raises(ValueError):
        reporting.save_table([], "empty", tmp_path)
