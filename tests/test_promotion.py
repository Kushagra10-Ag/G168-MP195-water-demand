import pandas as pd

from mp195.promotion import should_promote, split_by_date


def test_split_is_by_date_70_30():
    df = pd.DataFrame({
        "record_id": [f"R{i}" for i in range(10)],
        "date": [f"2026-07-{d:02d}" for d in (9, 3, 5, 1, 2, 10, 4, 6, 7, 8)]
    })

    first, last = split_by_date(df, 0.7)

    assert len(first) == 7 and len(last) == 3
    assert first["date"].max() < last["date"].min()


def test_promotion_needs_at_least_8_percent_gain():
    assert should_promote(100.0, 91.0)
    assert not should_promote(100.0, 92.5)
    assert not should_promote(100.0, 105.0)