"""Unit and integration tests for data integrity, VN_AQI, forecasting, and clustering."""
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from aqsystem.model import (
    POLLUTANTS,
    aqi_regime,
    category,
    dominant_pollutant,
    health_advisory,
    hourly_aqi,
    load_observations,
    nowcast,
    qa_report,
    sub_indices,
)
from aqsystem.services import (
    HORIZON,
    classify_cluster,
    feature_frame,
    predict_at,
    predict_regime,
    purged_expanding_folds,
    retrain_pipeline,
    train_classifier,
    train_clusters,
    train_forecast,
)
from aqsystem.viewmodel import AirQualityViewModel


def _synthetic_hourly(n_hours: int = 420, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_hours, freq="h", tz="UTC")
    t = np.arange(n_hours)
    diurnal = np.sin(2 * np.pi * t / 24.0)
    data = {
        "pm25": np.clip(30.0 + 12.0 * diurnal + rng.normal(0, 4.0, n_hours), 0.5, 300.0),
        "pm10": np.clip(60.0 + 20.0 * diurnal + rng.normal(0, 8.0, n_hours), 1.0, 500.0),
        "no2": np.clip(45.0 + 10.0 * diurnal + rng.normal(0, 6.0, n_hours), 1.0, 400.0),
        "so2": np.clip(10.0 + rng.normal(0, 2.0, n_hours), 0.5, 200.0),
        "co": np.clip(900.0 + 200.0 * diurnal + rng.normal(0, 80.0, n_hours), 50.0, 20000.0),
        "o3": np.clip(40.0 - 10.0 * diurnal + rng.normal(0, 5.0, n_hours), 1.0, 300.0),
    }
    return pd.DataFrame(data, index=idx, columns=POLLUTANTS)


def _write_archive(raw_dir: Path, df: pd.DataFrame, location_id: int = 999):
    csv_path = raw_dir / "sample.csv.gz"
    rows = []
    for ts, row in df.iterrows():
        for sid, p in enumerate(POLLUTANTS, start=1):
            rows.append({
                "location_id": location_id,
                "sensors_id": sid,
                "datetime": ts.isoformat(),
                "parameter": p,
                "units": "µg/m³",
                "value": float(row[p]),
            })
    # Add one negative row to verify rejection tracking.
    rows.append({
        "location_id": location_id,
        "sensors_id": 1,
        "datetime": df.index[0].isoformat(),
        "parameter": "pm25",
        "units": "µg/m³",
        "value": -5.0,
    })
    with gzip.open(csv_path, "wt", encoding="utf-8-sig", newline="") as f:
        pd.DataFrame(rows).to_csv(f, index=False)
    manifest = {
        "provider": "test",
        "location_id": location_id,
        "retrieved_utc": "2025-02-01T00:00:00+00:00",
        "files": [
            {
                "file": csv_path.name,
                "url": "https://example.invalid/sample.csv.gz",
                "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            }
        ],
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class ModelAndServiceTests(unittest.TestCase):
    def test_nowcast_and_aqi_rules(self):
        idx = pd.date_range("2025-01-01", periods=6, freq="h", tz="UTC")
        s = pd.Series([10.0, np.nan, np.nan, 20.0, 20.0, 20.0], index=idx)
        nc = nowcast(s)
        self.assertTrue(np.isnan(nc.iloc[1]))
        self.assertTrue(np.isnan(nc.iloc[2]))
        self.assertTrue(np.isfinite(nc.iloc[4]))
        # Analytical Decision 1459 NowCast at i=5: w = max(0.5, 10/20) = 0.5
        expected_nc5 = (20.0 * (1.0 + 0.5 + 0.25) + 10.0 * (0.5 ** 5)) / (1.0 + 0.5 + 0.25 + 0.5 ** 5)
        self.assertAlmostEqual(nc.iloc[5], expected_nc5, places=6)

        zeros = pd.Series([0.0, 0.0, 0.0], index=idx[:3])
        self.assertAlmostEqual(nowcast(zeros).iloc[2], 0.0, places=6)

        df = _synthetic_hourly(24)
        df.loc[df.index[12], "o3"] = np.nan
        aqi = hourly_aqi(df)
        self.assertTrue(np.isnan(aqi.iloc[12]))
        self.assertTrue(pd.isna(dominant_pollutant(df).iloc[12]))
        self.assertIn(dominant_pollutant(df).iloc[20], POLLUTANTS)
        self.assertTrue(sub_indices(df).iloc[20].notna().all())
        self.assertEqual(category(49.4), "Tốt")
        self.assertEqual(category(50.6), "Trung bình")
        self.assertEqual(category(150.0), "Kém")
        self.assertEqual(category(151.0), "Xấu")
        self.assertEqual(category(250.0), "Rất xấu")
        self.assertEqual(category(350.0), "Nguy hại")
        self.assertEqual(category(np.nan), "Chưa đủ dữ liệu")
        self.assertEqual(aqi_regime(40), "Tốt")
        self.assertEqual(aqi_regime(80), "Trung bình")
        self.assertEqual(aqi_regime(120), "Kém trở lên")
        self.assertIn("ngoài trời", health_advisory(40))

    def test_qa_report_flags_flatlines_and_extremes(self):
        df = _synthetic_hourly(20)
        df.iloc[2:10, df.columns.get_loc("no2")] = 0.0
        df.iloc[5, df.columns.get_loc("pm10")] = 750.0
        rep = qa_report(df, min_flatline_hours=6)
        self.assertEqual(rep["by_parameter"]["no2"]["flatline_runs_ge_6h"], 1)
        self.assertEqual(rep["by_parameter"]["no2"]["flatline_hours_ge_6h"], 8)
        self.assertEqual(rep["by_parameter"]["pm10"]["extreme_hours"], 1)

    def test_load_observations_checksum_and_rejection(self):
        df = _synthetic_hourly(10)
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            _write_archive(raw_dir, df)
            hourly, meta = load_observations(raw_dir)
            self.assertEqual(hourly.shape, (10, 6))
            self.assertEqual(meta["rejected_rows"], 1)
            self.assertEqual(meta["rejected_by_reason"]["negative_value"], 1)
            # Corrupt archive and verify checksum mismatch is rejected.
            (raw_dir / "sample.csv.gz").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                load_observations(raw_dir)

    def test_feature_frame_is_strictly_causal(self):
        df = _synthetic_hourly(240)
        t0 = df.index[190]
        base = feature_frame(df, target="vn_aqi")
        mutated = df.copy()
        mutated.loc[mutated.index > t0, :] = mutated.loc[mutated.index > t0, :] * 10.0 + 500.0
        after = feature_frame(mutated, target="vn_aqi")
        pd.testing.assert_frame_equal(base.loc[:t0], after.loc[:t0])

    def test_purged_expanding_folds_have_strict_gap(self):
        idx = pd.date_range("2025-01-01", periods=500, freq="h", tz="UTC")
        folds = purged_expanding_folds(idx, n_folds=4, horizon=HORIZON)
        self.assertGreaterEqual(len(folds), 3)
        for tr_m, va_m in folds:
            self.assertLess(idx[tr_m].max(), idx[va_m].min() - HORIZON)

    def test_forecast_and_clustering_pipeline_end_to_end(self):
        df = _synthetic_hourly(450)
        df.loc[df.index[390], "o3"] = np.nan
        for target in ("pm25", "vn_aqi"):
            bundle = train_forecast(df, target)
            self.assertEqual(bundle["model_name"], "random_forest")
            self.assertEqual(list(bundle["validation"].keys()), ["random_forest"])
            self.assertEqual(list(bundle["test_candidates"].keys()), ["random_forest"])
            self.assertIn(bundle["interval_mode"], ("symmetric", "asymmetric"))
            self.assertGreaterEqual(bundle["test_interval_coverage"], 0.0)
            self.assertLessEqual(bundle["test_interval_coverage"], 1.0)
            self.assertGreater(len(bundle["cv_folds"][bundle["model_name"]]), 0)
            if target == "vn_aqi":
                self.assertIn("above_100", bundle["test"])
                self.assertIn("above_150", bundle["test"])
                self.assertIn("above_200", bundle["test"])
            origin = df.index[410]
            pred = predict_at(bundle, df, origin)
            self.assertLessEqual(pred["lower"], pred["value"])
            self.assertLessEqual(pred["value"], pred["upper"])

        cl = train_clusters(df)
        self.assertEqual(cl["transform"], "log1p")
        self.assertGreaterEqual(cl["k"], 2)
        self.assertIn(cl["k"], cl["metrics_by_k"])
        self.assertIn("inertia", cl["metrics_by_k"][cl["k"]])
        clf_bundle = train_classifier(df)
        self.assertEqual(clf_bundle["model_name"], "random_forest_classifier")
        reg = predict_regime(clf_bundle, df, df.index[410])
        self.assertIn(reg["regime"], clf_bundle["classes"])
        sample = {p: 20.0 for p in POLLUTANTS}
        cid = classify_cluster(cl, sample)
        self.assertIn(cid, cl["profiles"].index)
        with self.assertRaises(ValueError):
            classify_cluster(cl, {**sample, "pm25": -1.0})

    def test_viewmodel_scenario_preserves_missing_exactly(self):
        raw_dir = Path("data/raw")
        art_dir = Path("artifacts")
        if not (raw_dir / "manifest.json").exists() or not (art_dir / "report.json").exists():
            self.skipTest("Real workspace data/artifacts not available")
        vm = AirQualityViewModel(raw_dir, art_dir)
        self.assertTrue(vm.manifest_matches)
        origins = vm.available_origins("pm25")
        self.assertGreater(len(origins), 0)
        detail = vm.forecast_detail("pm25", origins[0])
        sim = vm.scenario("pm25", origins[0], detail["origin_values"])
        self.assertAlmostEqual(sim, detail["value"], places=9)
        with self.assertRaises(ValueError):
            vm.scenario("pm25", origins[0], {**detail["origin_values"], "pm25": -1.0})
        with self.assertRaises(ValueError):
            vm.scenario("pm25", origins[0], {**detail["origin_values"], "pm25": float("inf")})

    def test_retrain_pipeline_on_temp_archive(self):
        df = _synthetic_hourly(260)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            out_dir = root / "out"
            raw_dir.mkdir()
            _write_archive(raw_dir, df)
            report = retrain_pipeline(raw_dir, out_dir)
            self.assertTrue((out_dir / "report.json").exists())
            self.assertTrue((out_dir / "pm25.joblib").exists())
            self.assertTrue((out_dir / "vn_aqi.joblib").exists())
            self.assertTrue((out_dir / "clusters.joblib").exists())
            self.assertEqual(report["clusters"]["transform"], "log1p")


if __name__ == "__main__":
    unittest.main()
