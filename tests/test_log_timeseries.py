"""행동 로그 시계열 집계 테스트 (Streamlit 화면 없이 집계 함수만)."""
from __future__ import annotations

import pandas as pd

from src.dashboard.log_timeseries import daily_event_counts, minute_event_counts


def test_daily_counts_by_event_type_in_funnel_order():
    frame = pd.DataFrame({
        "timestamp": ["2025-01-01T00:00:01", "2025-01-01T23:59:59", "2025-01-02T10:00:00",
                      "2025-01-02T11:00:00"],
        "event_type": ["view", "search", "view", "purchase"],
    })
    daily = daily_event_counts(frame)
    assert list(daily.columns) == ["search", "view", "purchase"]
    assert daily.loc["2025-01-01"].tolist() == [1, 1, 0]
    assert daily.loc["2025-01-02"].tolist() == [0, 1, 1]


def test_minute_counts_fill_empty_minutes_and_keep_window():
    frame = pd.DataFrame({
        "timestamp": ["2026-11-30T10:00:10", "2026-11-30T10:03:05", "2026-11-30T10:03:40",
                      "2026-11-30T10:05:59"],
        "event_type": ["view", "view", "cart", "view"],
    })
    per_minute = minute_event_counts(frame, window_minutes=4)
    assert len(per_minute) == 4                                    # 10:02 ~ 10:05
    assert str(per_minute.index[0]) == "2026-11-30 10:02:00"       # 10:00 이벤트는 창 밖
    assert per_minute.sum().to_dict() == {"view": 2, "cart": 1}
    assert per_minute.loc["2026-11-30 10:04:00"].sum() == 0        # 빈 분도 0으로 표시
