"""Presentation state and actions for the Streamlit view."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .model import (
    LOCAL_TZ,
    POLLUTANTS,
    category,
    dominant_pollutant,
    health_advisory,
    hourly_aqi,
    load_observations,
)
from .services import HORIZON, classify_cluster, predict_at, predict_regime, retrain_pipeline

PARAMETER_LABELS = {
    "pm25": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "no2": "NO₂ (µg/m³)",
    "so2": "SO₂ (µg/m³)",
    "co": "CO (µg/m³)",
    "o3": "O₃ (µg/m³)",
    "vn_aqi": "VN_AQI (điểm)",
}

MODEL_LABELS = {
    "persistence": "Giữ nguyên (Persistence)",
    "ridge": "Ridge (L2)",
    "elastic": "ElasticNet (L1+L2)",
    "huber": "Huber (Robust)",
    "linear": "Hồi quy tuyến tính (Linear)",
    "random_forest": "Random Forest",
    "hist_gb": "HistGradientBoosting (L1)",
}


class AirQualityViewModel:
    def __init__(self, raw: Path = Path("data/raw"), artifacts: Path = Path("artifacts")):
        self.raw = raw
        self.artifacts = artifacts
        self._load_state()

    def _load_state(self):
        self.hourly, self.metadata = load_observations(self.raw)
        self.aqi = hourly_aqi(self.hourly)
        self.dominant = dominant_pollutant(self.hourly)
        manifest_bytes = (self.raw / "manifest.json").read_bytes()
        self.manifest = json.loads(manifest_bytes.decode("utf-8"))
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        report_path = self.artifacts / "report.json"
        loaded = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        self.report_exists = report_path.exists()
        self.manifest_matches = (
            self.report_exists
            and loaded.get("data", {}).get("manifest_sha256") == self.manifest_sha256
        )
        self.report = loaded if self.manifest_matches else {}

    def available_origins(self, target: str) -> list[pd.Timestamp]:
        if target not in ("pm25", "vn_aqi"):
            raise ValueError("Mục tiêu không hợp lệ")
        path = self.artifacts / f"{target}.joblib"
        if not path.exists():
            return []
        values = self.hourly["pm25"] if target == "pm25" else self.aqi
        # Display only origins from the held-out Test window (after purged CV).
        start = self.report.get("forecasts", {}).get(target, {}).get("splits", {}).get("test_start")
        if not start:
            return []
        return list(values.index[values.notna() & (values.index >= pd.Timestamp(start))][::-1])

    def forecast(self, target: str, origin: pd.Timestamp) -> dict:
        if target not in ("pm25", "vn_aqi") or origin not in self.available_origins(target):
            raise ValueError("Thời điểm dự báo không hợp lệ")
        bundle = joblib.load(self.artifacts / f"{target}.joblib")
        return {
            **predict_at(bundle, self.hourly, origin),
            "model": bundle["model_name"],
            "radius": bundle["radius"],
            "interval_mode": bundle.get("interval_mode", "symmetric"),
            "test_coverage": bundle["test_interval_coverage"],
        }

    def forecast_detail(self, target: str, origin: pd.Timestamp) -> dict:
        result = self.forecast(target, origin)
        series = self.hourly["pm25"] if target == "pm25" else self.aqi
        origin_value = float(series.loc[origin])
        target_time = result["target_time"]
        actual = float(series.loc[target_time]) if (target_time in series.index and np.isfinite(series.loc[target_time])) else None
        origin_values = {
            p: (float(self.hourly.loc[origin, p]) if np.isfinite(self.hourly.loc[origin, p]) else None)
            for p in POLLUTANTS
        }
        missing = [p for p, v in origin_values.items() if v is None]
        hist_window = series.loc[(series.index >= origin - pd.Timedelta(72, unit="h")) & (series.index <= origin)]
        history = pd.DataFrame({"Quan trắc": hist_window.to_numpy(dtype=float)}, index=hist_window.index.tz_convert(LOCAL_TZ))
        history.loc[target_time.tz_convert(LOCAL_TZ), "Dự báo +24h"] = result["value"]
        if actual is not None:
            history.loc[target_time.tz_convert(LOCAL_TZ), "Thực tế +24h"] = actual
        return {
            **result,
            "origin": origin,
            "origin_value": origin_value,
            "actual_value": actual,
            "error": (result["value"] - actual) if actual is not None else None,
            "in_interval": (result["lower"] <= actual <= result["upper"]) if actual is not None else None,
            "origin_values": origin_values,
            "missing_origin_pollutants": missing,
            "health_advisory": health_advisory(result["value"]) if target == "vn_aqi" else None,
            "history": history.sort_index(),
        }

    def regime_prediction(self, origin: pd.Timestamp) -> dict | None:
        path = self.artifacts / "rf_classifier.joblib"
        if not path.exists() or "model_name" not in self.report.get("classifier", {}):
            return None
        bundle = joblib.load(path)
        return predict_regime(bundle, self.hourly, origin)

    def classifier_details(self) -> dict | None:
        info = self.report.get("classifier")
        if not info or "unavailable" in info:
            return info
        test_info = info.get("test", {})
        labels = test_info.get("labels", [])
        cm = test_info.get("confusion_matrix", [])
        cm_df = pd.DataFrame(cm, index=[f"Thực tế: {l}" for l in labels], columns=[f"Dự báo: {l}" for l in labels]) if cm else pd.DataFrame()
        return {
            "cv": info.get("cv", {}),
            "test": test_info,
            "confusion_matrix": cm_df,
            "feature_importance": pd.DataFrame([
                {"Đặc trưng": x["feature"], "Độ quan trọng": round(float(x["abs_value"]), 4)}
                for x in info.get("feature_importance", [])
            ]),
        }

    def scenario(self, target: str, origin: pd.Timestamp, values: dict) -> float:
        """Predict hypothetical +24h outcome. None/NaN preserves missingness."""
        if target not in ("pm25", "vn_aqi") or origin not in self.available_origins(target):
            raise ValueError("Thời điểm dự báo không hợp lệ")
        row = []
        for p in POLLUTANTS:
            raw_val = values.get(p, np.nan)
            if raw_val is None:
                row.append(np.nan)
                continue
            val = float(raw_val)
            if np.isnan(val):
                row.append(np.nan)
            elif not np.isfinite(val) or val < 0:
                raise ValueError(f"Giá trị không hợp lệ cho {p}: cần số không âm hoặc để trống")
            else:
                row.append(val)
        hypothetical = self.hourly.copy()
        hypothetical.loc[origin, list(POLLUTANTS)] = np.array(row, dtype=float)
        bundle = joblib.load(self.artifacts / f"{target}.joblib")
        return predict_at(bundle, hypothetical, origin)["value"]

    def cluster(self, values: dict) -> int:
        if "k" not in self.report.get("clusters", {}):
            raise ValueError("Chưa có mô hình phân cụm phù hợp với dữ liệu")
        bundle = joblib.load(self.artifacts / "clusters.joblib")
        return classify_cluster(bundle, values)

    def cluster_overview(self):
        if "k" not in self.report.get("clusters", {}):
            return None
        bundle = joblib.load(self.artifacts / "clusters.joblib")
        return bundle["plot"], bundle["profiles"], bundle["pca_variance"]

    def cluster_details(self) -> dict | None:
        if "k" not in self.report.get("clusters", {}):
            return None
        bundle = joblib.load(self.artifacts / "clusters.joblib")
        plot = bundle["plot"].copy()
        plot["cluster"] = plot["cluster"].map(lambda c: f"Cụm {int(c)}")

        profiles = bundle["profiles"].copy().round(2)
        profiles.index = [f"Cụm {int(c)}" for c in profiles.index]
        profiles.columns = [PARAMETER_LABELS[p] for p in profiles.columns]

        medians = bundle.get("medians")
        if medians is not None:
            medians = medians.copy().round(2)
            medians.index = [f"Cụm {int(c)}" for c in medians.index]
            medians.columns = [PARAMETER_LABELS[p] for p in medians.columns]

        summary_rows = []
        for cid, info in sorted(bundle.get("cluster_summary", {}).items(), key=lambda item: int(item[0])):
            summary_rows.append({
                "Cụm": f"Cụm {int(cid)}",
                "Số giờ": int(info["count"]),
                "Tỷ lệ (%)": round(float(info["pct"]), 1),
                "VN_AQI TB": round(float(info["mean_vn_aqi"]), 1) if info.get("mean_vn_aqi") is not None else None,
                "Chất trội": str(info["dominant_pollutant"]).upper() if info.get("dominant_pollutant") else "—",
            })

        k_rows = []
        for k, m in sorted(bundle.get("metrics_by_k", {}).items(), key=lambda item: int(item[0])):
            row = {
                "K": int(k),
                "Silhouette": round(float(m["silhouette"]), 4),
                "Calinski-Harabasz": round(float(m["calinski_harabasz"]), 1),
                "Davies-Bouldin": round(float(m["davies_bouldin"]), 3),
                "ARI (ổn định)": round(float(m["seed_stability_ari"]), 4),
                "Cụm nhỏ nhất (%)": round(float(m["min_cluster_pct"]), 1),
            }
            if "inertia" in m:
                row["Inertia (WCSS)"] = round(float(m["inertia"]), 1)
            k_rows.append(row)
        k_df = pd.DataFrame(k_rows)
        return {
            "k": int(bundle["k"]),
            "n": int(bundle["n"]),
            "transform": bundle.get("transform", "raw"),
            "plot": plot,
            "profiles": profiles,
            "medians": medians,
            "raw_profiles": bundle["profiles"].copy(),
            "summary": pd.DataFrame(summary_rows),
            "pca_variance": bundle["pca_variance"],
            "metrics_by_k": k_df,
            "scores_chart": k_df.set_index("K")[["Silhouette"]] if not k_df.empty else pd.DataFrame(),
            "elbow_chart": k_df.set_index("K")[["Inertia (WCSS)"]] if ("Inertia (WCSS)" in k_df.columns) else pd.DataFrame(),
        }

    def cluster_comparison(self, cluster_id: int, values: dict) -> pd.DataFrame | None:
        if "k" not in self.report.get("clusters", {}):
            return None
        bundle = joblib.load(self.artifacts / "clusters.joblib")
        profiles = bundle["profiles"]
        if cluster_id not in profiles.index:
            return None
        prof = profiles.loc[cluster_id]
        return pd.DataFrame([
            {
                "Thông số": PARAMETER_LABELS[p],
                "Giá trị nhập": round(float(values[p]), 2),
                f"TB Cụm {cluster_id}": round(float(prof[p]), 2),
                "Chênh lệch": round(float(values[p] - prof[p]), 2),
            }
            for p in POLLUTANTS
        ])

    @staticmethod
    def format_time(time: pd.Timestamp) -> str:
        return time.tz_convert(LOCAL_TZ).strftime("%d/%m/%Y %H:%M")

    def format_iso_time(self, value: str | None) -> str:
        return self.format_time(pd.Timestamp(value)) if value else "—"

    def data_range(self) -> tuple[str, str]:
        if self.hourly.empty:
            return "—", "—"
        return self.format_time(self.hourly.index[0]), self.format_time(self.hourly.index[-1])

    def _series_for(self, parameter: str) -> pd.Series:
        if parameter not in (*POLLUTANTS, "vn_aqi"):
            raise ValueError("Thông số không hợp lệ")
        return self.aqi if parameter == "vn_aqi" else self.hourly[parameter]

    def latest_snapshot(self) -> dict:
        def _latest(series: pd.Series) -> dict:
            last = series.last_valid_index()
            if last is None:
                return {"value": None, "time": "—", "delta_24h": None}
            val = float(series.loc[last])
            prev_ts = last - HORIZON
            prev = float(series.loc[prev_ts]) if (prev_ts in series.index and np.isfinite(series.loc[prev_ts])) else None
            return {"value": val, "time": self.format_time(last), "delta_24h": (val - prev) if prev is not None else None}

        pm25 = _latest(self.hourly["pm25"])
        aqi = _latest(self.aqi)
        aqi["category"] = category(aqi["value"]) if aqi["value"] is not None else "Chưa đủ dữ liệu"
        aqi["health_advisory"] = health_advisory(aqi["value"]) if aqi["value"] is not None else ""
        grid_hours = int(self.metadata["grid_hours"])
        observed_hours = int(self.metadata["observed_hours"])
        return {
            "pm25": pm25,
            "vn_aqi": aqi,
            "observed_hours": observed_hours,
            "grid_hours": grid_hours,
            "coverage_pct": (observed_hours / grid_hours * 100.0) if grid_hours else 0.0,
            "aqi_hours": int(self.aqi.notna().sum()),
            "pm25_model": self.report.get("forecasts", {}).get("pm25", {}).get("model_name"),
            "aqi_model": self.report.get("forecasts", {}).get("vn_aqi", {}).get("model_name"),
            "cluster_k": self.report.get("clusters", {}).get("k"),
        }

    def chart_data(self, parameter: str, days: int) -> pd.DataFrame:
        series = self._series_for(parameter)
        end = series.last_valid_index()
        if end is None:
            return series.iloc[:0].tz_convert(LOCAL_TZ).to_frame(parameter)
        return series.loc[series.index >= end - pd.Timedelta(days, unit="d")].tz_convert(LOCAL_TZ).to_frame(parameter)

    def window_stats(self, parameter: str, days: int) -> dict:
        series = self._series_for(parameter)
        end = series.last_valid_index()
        if end is None:
            return {"count": 0, "total": 0, "coverage_pct": 0.0, "mean": None, "median": None, "max": None, "min": None}
        window = series.loc[series.index >= end - pd.Timedelta(days, unit="d")]
        valid = window.dropna()
        if valid.empty:
            return {"count": 0, "total": len(window), "coverage_pct": 0.0, "mean": None, "median": None, "max": None, "min": None}
        return {
            "count": int(len(valid)),
            "total": int(len(window)),
            "coverage_pct": float(len(valid) / len(window) * 100.0),
            "mean": float(valid.mean()),
            "median": float(valid.median()),
            "max": float(valid.max()),
            "min": float(valid.min()),
        }

    def qa_table(self) -> pd.DataFrame:
        qa_params = self.metadata.get("qa", {}).get("by_parameter", {})
        grid_hours = int(self.metadata["grid_hours"])
        rows = []
        for p in POLLUTANTS:
            info = qa_params.get(p, {})
            count = int(info.get("non_missing", 0))
            rows.append({
                "Thông số": PARAMETER_LABELS[p],
                "Có dữ liệu (h)": count,
                "Độ phủ (%)": round(count / grid_hours * 100.0, 1) if grid_hours else 0.0,
                "Giá trị 0 (h)": int(info.get("zero_hours", 0)),
                "Kẹt ≥6h (đợt/h)": f"{info.get('flatline_runs_ge_6h', 0)} / {info.get('flatline_hours_ge_6h', 0)}",
                "Chuỗi dài nhất (h)": int(info.get("max_constant_run_h", 0)),
                "Vượt ngưỡng (h)": int(info.get("extreme_hours", 0)),
            })
        return pd.DataFrame(rows)

    def dominant_table(self) -> pd.DataFrame:
        counts = self.dominant.dropna().value_counts()
        if counts.empty:
            return pd.DataFrame()
        total = int(counts.sum())
        return pd.DataFrame([
            {"Chất trội": str(k).upper(), "Số giờ": int(v), "Tỷ lệ (%)": round(v / total * 100.0, 1)}
            for k, v in counts.items()
        ])

    def observation_table(self, days: int) -> pd.DataFrame:
        combined = self.hourly.copy()
        combined["vn_aqi"] = self.aqi
        end = combined.index.max()
        window = combined.loc[combined.index >= end - pd.Timedelta(days, unit="d")].copy()
        window.index = window.index.tz_convert(LOCAL_TZ).strftime("%d/%m/%Y %H:%M")
        window.index.name = "Thời gian (giờ VN)"
        window.columns = [PARAMETER_LABELS[c] for c in window.columns]
        return window.iloc[::-1].round(2)

    def forecast_evaluation(self, target: str) -> dict | None:
        info = self.report.get("forecasts", {}).get(target)
        if not info or "unavailable" in info:
            return info

        def _metric_rows(mapping: dict, split_label: str) -> list[dict]:
            rows = []
            for model_name, m in mapping.items():
                skill = m.get("skill_vs_persistence")
                r2 = m.get("r2")
                rows.append({
                    "Tập": split_label,
                    "Mô hình": MODEL_LABELS.get(model_name, model_name),
                    "n": int(m["n"]),
                    "MAE": round(float(m["mae"]), 2),
                    "RMSE": round(float(m["rmse"]), 2),
                    "MedAE": round(float(m["medae"]), 2) if m.get("medae") is not None else None,
                    "R²": round(float(r2), 3) if r2 is not None else None,
                    "Bias": round(float(m["bias_prediction_minus_actual"]), 2),
                    "Skill": round(float(skill), 3) if skill is not None else None,
                })
            return rows

        comp_df = pd.DataFrame(
            _metric_rows(info.get("validation", {}), "CV (OOF)")
            + _metric_rows(info.get("test_candidates", {}), "Test")
        )
        mae_pivot = {}
        for split_key, split_label in (("validation", "CV (OOF)"), ("test_candidates", "Test")):
            for model_name, m in info.get(split_key, {}).items():
                label = MODEL_LABELS.get(model_name, model_name)
                mae_pivot.setdefault(label, {})[split_label] = round(float(m["mae"]), 2)

        def _strat_df(key: str, col_name: str) -> pd.DataFrame:
            rows = []
            for bucket, m in info.get(key, {}).items():
                skill = m.get("skill_vs_persistence")
                rows.append({
                    col_name: bucket,
                    "n": int(m["n"]),
                    "MAE": round(float(m["mae"]), 2),
                    "RMSE": round(float(m["rmse"]), 2),
                    "Bias": round(float(m["bias_prediction_minus_actual"]), 2),
                    "Skill": round(float(skill), 3) if skill is not None else None,
                })
            return pd.DataFrame(rows)

        threshold_rows = []
        if target == "vn_aqi":
            for split_key, split_label in (("validation", "CV (OOF)"), ("test_candidates", "Test")):
                for model_name, m in info.get(split_key, {}).items():
                    for th in ("above_100", "above_150", "above_200"):
                        if th not in m:
                            continue
                        st_ = m[th]
                        threshold_rows.append({
                            "Tập": split_label,
                            "Mô hình": MODEL_LABELS.get(model_name, model_name),
                            "Ngưỡng": f"> {th.split('_')[1]}",
                            "Thực tế": int(st_["actual"]),
                            "Dự báo": int(st_["predicted"]),
                            "Precision": round(float(st_["precision"]), 3) if st_["precision"] is not None else None,
                            "Recall": round(float(st_["recall"]), 3) if st_["recall"] is not None else None,
                            "F1": round(float(st_["f1"]), 3) if st_["f1"] is not None else None,
                        })

        best = info["model_name"]
        fold_rows = [
            {
                "Fold": int(r["fold"]),
                "Từ (VN)": self.format_iso_time(r["val_start"]),
                "Đến (VN)": self.format_iso_time(r["val_end"]),
                "Train": int(r["train_n"]),
                "Val": int(r["val_n"]),
                "MAE": round(float(r["mae"]), 2),
                "RMSE": round(float(r["rmse"]), 2),
                "Bias": round(float(r["bias"]), 2),
            }
            for r in info.get("cv_folds", {}).get(best, [])
        ]

        interval_rows = []
        id_ = info.get("interval_diagnostics", {})
        for mode_key, mode_label in (("symmetric", "Đối xứng (±q90|e|)"), ("asymmetric", "Bất đối xứng (q05, q95)")):
            if mode_key in id_:
                item = id_[mode_key]
                interval_rows.append({
                    "Chế độ": mode_label,
                    "Đang dùng": "✓" if id_.get("selected_mode") == mode_key else "",
                    "Bao phủ Test (%)": round(float(item["test_coverage"]) * 100.0, 1),
                    "Độ rộng TB": round(float(item["test_mean_width"]), 2),
                    "Winkler (↓ tốt)": round(float(item["test_winkler"]), 2),
                })

        fi_rows = [
            {"Đặc trưng": item["feature"], "Trọng số": round(float(item["value"]), 3), "Độ lớn": round(float(item["abs_value"]), 3)}
            for item in info.get("feature_importance", [])
        ]
        monthly_df = _strat_df("test_by_month", "Tháng")
        return {
            "model_name": best,
            "model_label": MODEL_LABELS.get(best, best),
            "interval_mode": info.get("interval_mode", "symmetric"),
            "radius": float(info["radius"]),
            "test_coverage": float(info["test_interval_coverage"]),
            "test_mean_width": float(info.get("test_interval_mean_width", 2 * info["radius"])),
            "splits": info.get("splits", {}),
            "model_comparison": comp_df,
            "mae_chart": pd.DataFrame.from_dict(mae_pivot, orient="index"),
            "cv_folds": pd.DataFrame(fold_rows),
            "interval_table": pd.DataFrame(interval_rows),
            "threshold_table": pd.DataFrame(threshold_rows) if threshold_rows else None,
            "monthly_table": monthly_df,
            "monthly_chart": monthly_df.set_index("Tháng")[["MAE"]] if not monthly_df.empty else pd.DataFrame(),
            "hour_table": _strat_df("test_by_hour_block", "Khung giờ"),
            "level_table": _strat_df("test_by_level", "Mức nồng độ/chỉ số"),
            "feature_importance": pd.DataFrame(fi_rows),
            "features": info.get("features", []),
            "raw_report": info,
        }

    def observations_csv_bytes(self) -> bytes:
        combined = self.hourly.copy()
        combined["vn_aqi"] = self.aqi
        combined.index = combined.index.tz_convert(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S%z")
        combined.index.name = "time_vn"
        return combined.to_csv().encode("utf-8-sig")

    def report_json_bytes(self) -> bytes:
        return json.dumps(self.report, ensure_ascii=False, indent=2).encode("utf-8")

    def manifest_files_table(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"Tệp": i.get("file", ""), "SHA-256": i.get("sha256", "")}
            for i in self.manifest.get("files", [])
        ])

    def retrain(self) -> dict:
        report = retrain_pipeline(self.raw, self.artifacts)
        self._load_state()
        return report
