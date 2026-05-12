from __future__ import annotations

from datetime import datetime, timedelta, timezone

UTC_PLUS_3 = timezone(timedelta(hours=3))


def now_utc_plus_3() -> datetime:
    return datetime.now(tz=UTC_PLUS_3)


def make_run_id(prefix: str) -> str:
    ts = now_utc_plus_3().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}_utcplus3"
