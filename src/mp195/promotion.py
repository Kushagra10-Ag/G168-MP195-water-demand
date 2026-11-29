"""
Splitting later.csv and the client's promotion rule (owner: Ayush).
"""


def split_by_date(df, first_fraction=0.7):
    """Sort by date, then cut: the first 70% to retrain on, the last 30% to check on."""
    ordered = df.sort_values(["date", "record_id"]).reset_index(drop=True)
    cut = int(len(ordered) * first_fraction)
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def should_promote(mae_v1, mae_v2, min_improvement=0.08):
    """Client rule: promote v2 only if its MAE is at least 8% lower than v1's."""
    return (mae_v1 - mae_v2) / mae_v1 >= min_improvement