"""Observation parsing, data QA diagnostics, and hourly VN_AQI calculation.

No observations are fabricated or silently altered. Physical anomalies and
stuck-sensor flatlines are reported transparently via ``qa_report``.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

POLLUTANTS = ("pm25", "pm10", "no2", "so2", "co", "o3")
INDEX_BP = [0, 50, 100, 150, 200, 300, 400, 500]
BREAKPOINTS = {
    "pm25": [0, 25, 50, 80, 150, 250, 350, 500],
    "pm10": [0, 50, 150, 250, 350, 420, 500, 600],
    "no2": [0, 100, 200, 700, 1200, 2350, 3100, 3850],
    "so2": [0, 125, 350, 550, 800, 1600, 2100, 2630],
    "co": [0, 10000, 30000, 45000, 60000, 90000, 120000, 150000],
    "o3": [0, 160, 200, 300, 400, 800, 1000, 1200],
}
# Reference high-value QA flags (µg/m³) aligned with upper AQI/sensor ranges.
EXTREME_THRESHOLDS = {
    "pm25": 500.0,
    "pm10": 600.0,
    "no2": 1000.0,
    "so2": 1000.0,
    "co": 50000.0,
    "o3": 500.0,
}
LOCAL_TZ = "Asia/Ho_Chi_Minh"
EXPECTED_UNIT = "µg/m³"


def load_observations(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Load and verify archived OpenAQ CSV.GZ files using manifest SHA-256."""
    manifest_bytes = (raw_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    location = int(manifest["location_id"])
    frames = []
    for item in manifest["files"]:
        name = item["file"]
        if Path(name).name != name:
            raise ValueError("Invalid archive filename")
        path = raw_dir / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {name}")
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            frames.append(pd.read_csv(stream))
    if not frames:
        raise ValueError("No observations")
    data = pd.concat(frames, ignore_index=True)
    required = {"location_id", "sensors_id", "datetime", "parameter", "units", "value"}
    if not required.issubset(data.columns):
        raise ValueError("Unexpected OpenAQ archive schema")
    if not (data["location_id"] == location).all():
        raise ValueError("Mixed station IDs")

    raw_rows = len(data)
    data["datetime"] = pd.to_datetime(data["datetime"], utc=True, errors="coerce", format="mixed")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    bad_param = ~data["parameter"].isin(POLLUTANTS)
    bad_unit = ~data["units"].eq(EXPECTED_UNIT)
    bad_dt = data["datetime"].isna()
    bad_nonfinite = ~np.isfinite(data["value"])
    bad_negative = np.isfinite(data["value"]) & (data["value"] < 0)
    rejected_by_reason = {
        "unsupported_parameter": int(bad_param.sum()),
        "unexpected_unit": int(bad_unit.sum()),
        "invalid_timestamp": int(bad_dt.sum()),
        "non_finite_value": int(bad_nonfinite.sum()),
        "negative_value": int(bad_negative.sum()),
    }

    valid = ~(bad_param | bad_unit | bad_dt | bad_nonfinite | bad_negative)
    rejected = int((~valid).sum())
    data = data.loc[valid].copy()
    before_dedup = len(data)
    data = data.drop_duplicates(["sensors_id", "datetime", "parameter", "value"])
    exact_duplicates_dropped = before_dedup - len(data)

    if data.duplicated(["sensors_id", "datetime", "parameter"]).any():
        raise ValueError("Conflicting observations for the same sensor and time")
    if data.empty:
        raise ValueError("No usable observations")
    if (data.groupby("parameter")["sensors_id"].nunique() > 1).any():
        raise ValueError("Multiple sensors for one parameter; select a sensor explicitly")

    data["hour"] = data["datetime"].dt.floor("h")
    hourly = data.pivot_table(index="hour", columns="parameter", values="value", aggfunc="mean")
    hourly = hourly.reindex(columns=POLLUTANTS).sort_index().asfreq("h")
    hourly.index.name = "time_utc"

    metadata = {
        "location_id": location,
        "provider": manifest["provider"],
        "retrieved_utc": manifest["retrieved_utc"],
        "raw_rows": raw_rows,
        "rejected_rows": rejected,
        "rejected_by_reason": rejected_by_reason,
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "source_rows": len(data),
        "observed_hours": int(hourly.notna().any(axis=1).sum()),
        "grid_hours": len(hourly),
        "qa": qa_report(hourly),
    }
    return hourly, metadata


def _count_flatline_runs(series: pd.Series, min_run: int = 6) -> dict:
    valid = series.dropna()
    if valid.empty:
        return {"runs": 0, "hours": 0, "max_run": 0}
    groups = (valid != valid.shift(1)).cumsum()
    lengths = valid.groupby(groups).size()
    flagged = lengths[lengths >= min_run]
    return {
        "runs": int(len(flagged)),
        "hours": int(flagged.sum()),
        "max_run": int(lengths.max()),
    }


def qa_report(hourly: pd.DataFrame, min_flatline_hours: int = 6) -> dict:
    """Summarize missingness, zeros, flatline runs, and extreme values per pollutant."""
    grid_hours = len(hourly)
    by_parameter = {}
    for pol in POLLUTANTS:
        s = hourly[pol]
        non_missing = int(s.notna().sum())
        flat = _count_flatline_runs(s, min_run=min_flatline_hours)
        threshold = EXTREME_THRESHOLDS[pol]
        by_parameter[pol] = {
            "non_missing": non_missing,
            "missing_pct": round((1.0 - non_missing / grid_hours) * 100.0, 2) if grid_hours else 100.0,
            "zero_hours": int(s.eq(0.0).sum()),
            "extreme_threshold": threshold,
            "extreme_hours": int(s.gt(threshold).sum()),
            "flatline_runs_ge_6h": flat["runs"],
            "flatline_hours_ge_6h": flat["hours"],
            "max_constant_run_h": flat["max_run"],
        }
    return {
        "min_flatline_hours": min_flatline_hours,
        "by_parameter": by_parameter,
    }


def nowcast(series: pd.Series) -> pd.Series:
    """Weighted trailing 12-hour NowCast value (Decision 1459/QĐ-TCMT).

    Requires at least two finite observations within the latest three hours.
    """
    values = series.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    for i in range(len(values)):
        window = values[max(0, i - 11):i + 1][::-1]
        if np.isfinite(window[:3]).sum() < 2:
            continue
        valid = np.isfinite(window)
        observed = window[valid]
        max_val = float(observed.max())
        weight = max(0.5, float(observed.min()) / max_val) if max_val > 0 else 0.5
        weights = weight ** np.arange(len(window))[valid]
        result[i] = np.average(observed, weights=weights)
    return pd.Series(result, index=series.index)


def sub_indices(hourly: pd.DataFrame) -> pd.DataFrame:
    """Compute hourly sub-index (0-500) for each of the six VN_AQI pollutants."""
    subs = pd.DataFrame(index=hourly.index)
    for pol in POLLUTANTS:
        values = nowcast(hourly[pol]) if pol in ("pm25", "pm10") else hourly[pol]
        subs[pol] = np.interp(values, BREAKPOINTS[pol], INDEX_BP, left=np.nan, right=500)
    return subs


def hourly_aqi(hourly: pd.DataFrame) -> pd.Series:
    """Full six-parameter VN_AQI only. Missing parameters leave the index NaN."""
    subs = sub_indices(hourly)
    return np.floor(subs.max(axis=1, skipna=False) + 0.5).rename("vn_aqi_hour")


def dominant_pollutant(hourly: pd.DataFrame) -> pd.Series:
    """Pollutant driving VN_AQI on hours where all six sub-indices exist."""
    subs = sub_indices(hourly)
    complete = subs.notna().all(axis=1)
    result = pd.Series(pd.NA, index=hourly.index, dtype="object", name="dominant_pollutant")
    if complete.any():
        result.loc[complete] = subs.loc[complete].idxmax(axis=1)
    return result


def category(value: float) -> str:
    """Return official Vietnamese VN_AQI category label for a rounded AQI value."""
    if not np.isfinite(value):
        return "Chưa đủ dữ liệu"
    for ceiling, label in [
        (50, "Tốt"),
        (100, "Trung bình"),
        (150, "Kém"),
        (200, "Xấu"),
        (300, "Rất xấu"),
        (float("inf"), "Nguy hại"),
    ]:
        if round(value) <= ceiling:
            return label
    return "Chưa đủ dữ liệu"


def aqi_regime(value: float) -> str:
    """Group VN_AQI into three balanced regimes for +24h classification."""
    if not np.isfinite(value):
        return "Chưa đủ dữ liệu"
    rounded = round(value)
    if rounded <= 50:
        return "Tốt"
    if rounded <= 100:
        return "Trung bình"
    return "Kém trở lên"


def health_advisory(value: float) -> str:
    """Reference health guidance by VN_AQI level (not an official alert)."""
    label = category(value)
    guidance = {
        "Tốt": "Chất lượng không khí tốt; phù hợp cho các hoạt động ngoài trời bình thường.",
        "Trung bình": "Nhóm nhạy cảm nên lưu ý theo dõi nếu hoạt động ngoài trời kéo dài.",
        "Kém": "Nhóm nhạy cảm (trẻ em, người cao tuổi, bệnh hô hấp/tim mạch) nên giảm vận động mạnh ngoài trời.",
        "Xấu": "Mọi người nên hạn chế hoạt động ngoài trời kéo dài; cân nhắc đeo khẩu trang lọc bụi mịn.",
        "Rất xấu": "Nên hạn chế tối đa ra ngoài; đóng cửa sổ và ưu tiên sinh hoạt trong nhà.",
        "Nguy hại": "Tránh hoàn toàn hoạt động ngoài trời và theo dõi sát khuyến cáo chính thức của cơ quan chức năng.",
    }
    return guidance.get(label, "Chưa đủ dữ liệu để đưa ra khuyến nghị tham khảo.")
