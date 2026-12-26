"""Causal feature engineering, purged time-series CV, conformal forecasting, and clustering."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_fscore_support,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .model import LOCAL_TZ, POLLUTANTS, aqi_regime, dominant_pollutant, hourly_aqi, load_observations, nowcast

HORIZON = pd.Timedelta(24, unit="h")
CONFORMAL_ALPHA = 0.10


def feature_frame(hourly: pd.DataFrame, target: str = "vn_aqi") -> pd.DataFrame:
    """Build strictly causal predictors (<= origin time) with no annual overfit.

    Why no ``doy_sin/cos`` or ``add_indicator=True``:
    - With ~1.5-2 years of sparse station data, annual harmonics overfit a single
      seasonal cycle.
    - Station outages occur in contiguous multi-month blocks, so missingness
      indicators leak calendar-regime intercepts and hurt out-of-sample generalization.
    """
    local = hourly.index.tz_convert(LOCAL_TZ)
    pm = hourly["pm25"]
    x = pd.DataFrame(index=hourly.index)
    for pol in POLLUTANTS:
        x[pol] = hourly[pol]
    x["nowcast_pm25"] = nowcast(pm)
    x["nowcast_pm10"] = nowcast(hourly["pm10"])

    if target == "vn_aqi":
        aqi = hourly_aqi(hourly)
        x["aqi_now"] = aqi
        for lag in (1, 3, 24, 48, 72, 168):
            x[f"aqi_lag_{lag}"] = aqi.shift(lag)
        x["aqi_same_h_3d"] = pd.concat(
            [aqi.shift(24), aqi.shift(48), aqi.shift(72)], axis=1
        ).mean(axis=1)
        x["aqi_diff_24"] = aqi - aqi.shift(24)

    for lag in (1, 3, 6, 12, 24, 48, 72, 168):
        x[f"pm25_lag_{lag}"] = pm.shift(lag)
    for pol in ("pm10", "no2", "co", "o3"):
        x[f"{pol}_lag_24"] = hourly[pol].shift(24)

    x["pm25_mean_6"] = pm.rolling(6, min_periods=3).mean()
    x["pm25_mean_24"] = pm.rolling(24, min_periods=12).mean()
    x["pm25_std_24"] = pm.rolling(24, min_periods=12).std()
    x["pm25_min_24"] = pm.rolling(24, min_periods=12).min()
    x["pm25_max_24"] = pm.rolling(24, min_periods=12).max()
    x["pm25_mean_168"] = pm.rolling(168, min_periods=48).mean()
    x["pm25_same_h_3d"] = pd.concat(
        [pm.shift(24), pm.shift(48), pm.shift(72)], axis=1
    ).mean(axis=1)

    x["pm25_diff_1"] = pm - pm.shift(1)
    x["pm25_diff_3"] = pm - pm.shift(3)
    x["pm25_diff_24"] = pm - pm.shift(24)
    ratio = np.where(hourly["pm10"] > 1.0, (pm / hourly["pm10"]).clip(0.0, 2.0), np.nan)
    x["pm25_pm10_ratio"] = ratio

    x["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    x["day_sin"] = np.sin(2 * np.pi * local.dayofweek / 7)
    x["day_cos"] = np.cos(2 * np.pi * local.dayofweek / 7)
    x["is_weekend"] = (local.dayofweek >= 5).astype(float)
    return x


def _smape(y: np.ndarray, pred: np.ndarray) -> float | None:
    denom = np.abs(y) + np.abs(pred)
    mask = denom > 0
    if not mask.any():
        return None
    return float(np.mean(200.0 * np.abs(pred[mask] - y[mask]) / denom[mask]))


def _winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = CONFORMAL_ALPHA) -> float:
    width = hi - lo
    below = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0)
    above = np.where(y > hi, (2.0 / alpha) * (y - hi), 0.0)
    return float(np.mean(width + below + above))


def metrics(y, pred, target: str, persistence_mae: float | None = None) -> dict:
    """Compute point accuracy, skill score, and (for VN_AQI) exceedance detection."""
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    mae = float(mean_absolute_error(y, pred))
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    r2 = float(r2_score(y, pred)) if len(y) >= 2 and np.std(y) > 0 else None
    result = {
        "n": int(len(y)),
        "mae": mae,
        "rmse": rmse,
        "medae": float(median_absolute_error(y, pred)),
        "r2": r2,
        "smape": _smape(y, pred),
        "bias_prediction_minus_actual": float(np.mean(pred - y)),
    }
    if persistence_mae is not None and persistence_mae > 0:
        result["skill_vs_persistence"] = float(1.0 - mae / persistence_mae)
    for threshold in ((100, 150, 200) if target == "vn_aqi" else ()):
        actual, predicted = y > threshold, pred > threshold
        tp = int((actual & predicted).sum())
        pred_pos = int(predicted.sum())
        act_pos = int(actual.sum())
        prec = tp / pred_pos if pred_pos else None
        rec = tp / act_pos if act_pos else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
        result[f"above_{threshold}"] = {
            "actual": act_pos,
            "predicted": pred_pos,
            "tp": tp,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    return result


def purged_expanding_folds(
    index: pd.DatetimeIndex,
    n_folds: int = 4,
    min_train_frac: float = 0.35,
    horizon: pd.Timedelta = HORIZON,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create expanding temporal CV folds using sklearn TimeSeriesSplit with >= horizon gap."""
    n = len(index)
    gap_rows = max(1, int(horizon.total_seconds() // 3600))
    folds = []
    if n >= (n_folds + 1) * 20 + gap_rows:
        tss = TimeSeriesSplit(n_splits=n_folds, gap=gap_rows)
        for tr_idx, va_idx in tss.split(index):
            tr_idx = tr_idx[index[tr_idx] < (index[va_idx[0]] - horizon)]
            if len(tr_idx) >= 20 and len(va_idx) >= 5:
                tr_mask = np.zeros(n, dtype=bool)
                va_mask = np.zeros(n, dtype=bool)
                tr_mask[tr_idx] = True
                va_mask[va_idx] = True
                folds.append((tr_mask, va_mask))
    if not folds:
        cut = index[int(n * 0.7)]
        tr_mask = np.asarray(index < (cut - horizon))
        va_mask = np.asarray(index >= cut)
        if tr_mask.sum() >= 15 and va_mask.sum() >= 5:
            folds.append((tr_mask, va_mask))
    return folds


def _candidate_models() -> dict:
    return {
        "persistence": None,
        "ridge": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=500.0),
        ),
        "elastic": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            ElasticNet(alpha=0.5, l1_ratio=0.3, max_iter=3000),
        ),
        "huber": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            HuberRegressor(alpha=20.0, max_iter=500),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestRegressor(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=1,
            ),
        ),
        "hist_gb": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=150,
            learning_rate=0.04,
            max_leaf_nodes=23,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=42,
        ),
    }


def _conformal_quantiles(residuals: np.ndarray, alpha: float = CONFORMAL_ALPHA) -> tuple[float, float, float]:
    """Finite-sample split-conformal symmetric radius and asymmetric signed bounds."""
    n = len(residuals)
    sym_q = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    lo_q = max(0.0, float(np.floor((n + 1) * (alpha / 2.0)) / n))
    hi_q = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha / 2.0)) / n))
    radius = float(np.quantile(np.abs(residuals), sym_q, method="higher"))
    q_low = float(np.quantile(residuals, lo_q, method="lower"))
    q_high = float(np.quantile(residuals, hi_q, method="higher"))
    return radius, q_low, q_high


def _extract_feature_importance(model, feature_names: list[str]) -> list[dict]:
    if model is None:
        return []
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    scores = None
    kind = None
    if hasattr(estimator, "coef_"):
        scores = np.asarray(estimator.coef_, dtype=float)
        kind = "standardized_coef"
    elif hasattr(estimator, "feature_importances_"):
        scores = np.asarray(estimator.feature_importances_, dtype=float)
        kind = "impurity_importance"
    if scores is None or len(scores) != len(feature_names):
        return []
    pairs = [
        {"feature": name, "value": float(val), "abs_value": float(abs(val)), "kind": kind}
        for name, val in zip(feature_names, scores)
    ]
    pairs.sort(key=lambda item: item["abs_value"], reverse=True)
    return pairs[:15]


def _stratified_test_metrics(
    test_index: pd.DatetimeIndex,
    test_y: np.ndarray,
    test_pred: np.ndarray,
    test_base: np.ndarray,
    target: str,
    level_edges: tuple[float, float],
) -> tuple[dict, dict, dict]:
    target_local = test_index.tz_convert(LOCAL_TZ) + HORIZON
    by_month = {}
    for month in sorted(set(target_local.strftime("%Y-%m"))):
        mask = target_local.strftime("%Y-%m") == month
        p_mae = float(mean_absolute_error(test_y[mask], test_base[mask]))
        by_month[month] = metrics(test_y[mask], test_pred[mask], target, persistence_mae=p_mae)

    hours = target_local.hour
    hour_blocks = [
        ("00-05 (Đêm)", (hours >= 0) & (hours <= 5)),
        ("06-11 (Sáng)", (hours >= 6) & (hours <= 11)),
        ("12-17 (Chiều)", (hours >= 12) & (hours <= 17)),
        ("18-23 (Tối)", (hours >= 18) & (hours <= 23)),
    ]
    by_hour = {}
    for label, mask in hour_blocks:
        if mask.any():
            p_mae = float(mean_absolute_error(test_y[mask], test_base[mask]))
            by_hour[label] = metrics(test_y[mask], test_pred[mask], target, persistence_mae=p_mae)

    q33, q67 = level_edges
    level_bins = [
        (f"Thấp (≤ {q33:.0f})", test_y <= q33),
        (f"Trung bình ({q33:.0f}–{q67:.0f})", (test_y > q33) & (test_y <= q67)),
        (f"Cao (> {q67:.0f})", test_y > q67),
    ]
    by_level = {}
    for label, mask in level_bins:
        if mask.any():
            p_mae = float(mean_absolute_error(test_y[mask], test_base[mask]))
            by_level[label] = metrics(test_y[mask], test_pred[mask], target, persistence_mae=p_mae)
    return by_month, by_hour, by_level


def train_forecast(hourly: pd.DataFrame, target: str) -> dict:
    """Select best model via purged expanding CV and calibrate conformal intervals."""
    if target not in ("pm25", "vn_aqi"):
        raise ValueError("Unknown target")
    x = feature_frame(hourly, target=target)
    series = hourly["pm25"] if target == "pm25" else hourly_aqi(hourly)
    y = series.shift(-24)
    # Require observed origin and target for apples-to-apples persistence comparison.
    valid = series.notna() & y.notna()
    x, y, baseline = x.loc[valid], y.loc[valid], series.loc[valid]
    if len(x) < 40:
        raise ValueError(f"Only {len(x)} valid {target} pairs; at least 40 required")

    cap = 500.0 if target == "vn_aqi" else None
    cut_test = x.index[int(len(x) * 0.82)]
    dev_mask = np.asarray(x.index < cut_test - HORIZON)
    test_mask = np.asarray(x.index >= cut_test)
    if dev_mask.sum() < 25 or test_mask.sum() < 5:
        raise ValueError("Insufficient observations after 24-hour temporal purging")

    x_dev, y_dev, b_dev = x.loc[dev_mask], y.loc[dev_mask], baseline.loc[dev_mask]
    x_test, y_test, b_test = x.loc[test_mask], y.loc[test_mask], baseline.loc[test_mask]
    folds = purged_expanding_folds(x_dev.index, n_folds=4, min_train_frac=0.35, horizon=HORIZON)
    if not folds:
        raise ValueError("Insufficient observations to construct purged CV folds")

    candidates = _candidate_models()
    cv_summary = {}
    cv_folds_report = {}
    oof_residuals = {}
    oof_y_by_model = {}
    oof_pred_by_model = {}

    for name, template in candidates.items():
        fold_rows = []
        y_parts, p_parts = [], []
        for fold_idx, (tr_m, va_m) in enumerate(folds, start=1):
            if template is None:
                pred = b_dev.iloc[va_m].to_numpy()
            else:
                mdl = clone(template)
                mdl.fit(x_dev.iloc[tr_m], y_dev.iloc[tr_m])
                pred = mdl.predict(x_dev.iloc[va_m])
            pred = np.clip(pred, 0.0, cap)
            y_va = y_dev.iloc[va_m].to_numpy()
            b_va = b_dev.iloc[va_m].to_numpy()
            p_mae = float(mean_absolute_error(y_va, b_va))
            fm = metrics(y_va, pred, target, persistence_mae=p_mae)
            fold_rows.append({
                "fold": fold_idx,
                "val_start": str(x_dev.index[va_m][0]),
                "val_end": str(x_dev.index[va_m][-1]),
                "train_n": int(tr_m.sum()),
                "val_n": int(va_m.sum()),
                "mae": fm["mae"],
                "rmse": fm["rmse"],
                "bias": fm["bias_prediction_minus_actual"],
            })
            y_parts.append(y_va)
            p_parts.append(pred)

        all_y = np.concatenate(y_parts)
        all_p = np.concatenate(p_parts)
        oof_y_by_model[name] = all_y
        oof_pred_by_model[name] = all_p
        oof_residuals[name] = all_y - all_p
        cv_folds_report[name] = fold_rows
        pers_oof_mae = float(mean_absolute_error(oof_y_by_model["persistence"], oof_pred_by_model["persistence"]))
        agg = metrics(all_y, all_p, target, persistence_mae=pers_oof_mae)
        agg["cv_mae_mean"] = float(np.mean([r["mae"] for r in fold_rows]))
        agg["cv_mae_std"] = float(np.std([r["mae"] for r in fold_rows]))
        agg["cv_rmse_mean"] = float(np.mean([r["rmse"] for r in fold_rows]))
        cv_summary[name] = agg

    # Strict model selection on purged CV ONLY (never peeking at held-out Test).
    best = min(
        cv_summary,
        key=lambda name: (cv_summary[name]["cv_mae_mean"], cv_summary[name]["cv_rmse_mean"]),
    )

    fitted = {}
    test_candidates = {}
    test_y_arr = y_test.to_numpy()
    test_base_arr = b_test.to_numpy()
    pers_test_mae = float(mean_absolute_error(test_y_arr, test_base_arr))
    for name, template in candidates.items():
        if template is None:
            pred = test_base_arr
        else:
            mdl = clone(template)
            mdl.fit(x_dev, y_dev)
            fitted[name] = mdl
            pred = mdl.predict(x_test)
        pred = np.clip(pred, 0.0, cap)
        test_candidates[name] = metrics(test_y_arr, pred, target, persistence_mae=pers_test_mae)

    best_model = fitted.get(best)
    best_test_pred = test_base_arr if best_model is None else np.clip(best_model.predict(x_test), 0.0, cap)
    radius, q_low, q_high = _conformal_quantiles(oof_residuals[best], alpha=CONFORMAL_ALPHA)

    # Select interval mode strictly from out-of-fold CV residuals (no Test peeking).
    oof_sym_width = 2.0 * radius
    oof_asym_width = q_high - q_low
    oof_asymmetry = abs(q_high + q_low) / radius if radius > 0 else 0.0
    interval_mode = "asymmetric" if (oof_asymmetry > 0.15 or oof_asym_width < oof_sym_width) else "symmetric"

    sym_lo = np.clip(best_test_pred - radius, 0.0, cap)
    sym_hi = np.clip(best_test_pred + radius, 0.0, cap)
    asym_lo = np.clip(best_test_pred + q_low, 0.0, cap)
    asym_hi = np.clip(best_test_pred + q_high, 0.0, cap)
    sym_cov = float(((test_y_arr >= sym_lo) & (test_y_arr <= sym_hi)).mean())
    asym_cov = float(((test_y_arr >= asym_lo) & (test_y_arr <= asym_hi)).mean())
    sym_winkler = _winkler_score(test_y_arr, sym_lo, sym_hi)
    asym_winkler = _winkler_score(test_y_arr, asym_lo, asym_hi)

    level_edges = (
        float(np.quantile(y_dev.to_numpy(), 1.0 / 3.0)),
        float(np.quantile(y_dev.to_numpy(), 2.0 / 3.0)),
    )
    by_month, by_hour, by_level = _stratified_test_metrics(
        x_test.index, test_y_arr, best_test_pred, test_base_arr, target, level_edges
    )

    test_lo = asym_lo if interval_mode == "asymmetric" else sym_lo
    test_hi = asym_hi if interval_mode == "asymmetric" else sym_hi
    test_cov = asym_cov if interval_mode == "asymmetric" else sym_cov

    return {
        "target": target,
        "model_name": best,
        "model": best_model,
        "features": list(x.columns),
        "radius": radius,
        "q_low": q_low,
        "q_high": q_high,
        "interval_mode": interval_mode,
        "conformal_alpha": CONFORMAL_ALPHA,
        "interval_diagnostics": {
            "selected_mode": interval_mode,
            "symmetric": {
                "radius": radius,
                "test_coverage": sym_cov,
                "test_mean_width": float(np.mean(sym_hi - sym_lo)),
                "test_winkler": sym_winkler,
            },
            "asymmetric": {
                "q_low": q_low,
                "q_high": q_high,
                "test_coverage": asym_cov,
                "test_mean_width": float(np.mean(asym_hi - asym_lo)),
                "test_winkler": asym_winkler,
            },
        },
        "validation": cv_summary,
        "cv_folds": cv_folds_report,
        "test": metrics(test_y_arr, best_test_pred, target, persistence_mae=pers_test_mae),
        "test_candidates": test_candidates,
        "test_by_month": by_month,
        "test_by_hour_block": by_hour,
        "test_by_level": by_level,
        "test_interval_coverage": test_cov,
        "test_interval_mean_width": float(np.mean(test_hi - test_lo)),
        "feature_importance": _extract_feature_importance(best_model, list(x.columns)),
        "splits": {
            "cv_strategy": "TimeSeriesSplit_gap_24h",
            "n_folds": len(folds),
            "purge_hours": int(HORIZON.total_seconds() // 3600),
            "train_n": int(dev_mask.sum()),
            "validation_n": int(sum(int(va.sum()) for _, va in folds)),
            "test_n": int(test_mask.sum()),
            "validation_start": str(x_dev.index[folds[0][1]][0]),
            "test_start": str(cut_test),
            "last_origin": str(x.index[-1]),
        },
    }


def predict_at(bundle: dict, hourly: pd.DataFrame, origin: pd.Timestamp) -> dict:
    """Predict +24h value and conformal interval at a causal origin timestamp."""
    target = bundle["target"]
    x = feature_frame(hourly, target=target)
    if origin not in x.index:
        raise ValueError("Origin not in hourly grid")
    baseline = hourly.loc[origin, "pm25"] if target == "pm25" else hourly_aqi(hourly).loc[origin]
    if not np.isfinite(baseline):
        raise ValueError("Insufficient observed data at origin")
    model = bundle["model"]
    value = float(baseline if model is None else model.predict(x.loc[[origin], bundle["features"]])[0])
    cap = 500.0 if target == "vn_aqi" else None
    value = max(0.0, min(cap, value)) if cap is not None else max(0.0, value)
    if bundle.get("interval_mode") == "asymmetric" and "q_low" in bundle and "q_high" in bundle:
        raw_lo = value + float(bundle["q_low"])
        raw_hi = value + float(bundle["q_high"])
    else:
        r = float(bundle["radius"])
        raw_lo, raw_hi = value - r, value + r
    lower = max(0.0, raw_lo)
    upper = min(cap, raw_hi) if cap is not None else raw_hi
    return {
        "value": value,
        "lower": lower,
        "upper": max(lower, upper),
        "target_time": origin + HORIZON,
    }


def train_clusters(hourly: pd.DataFrame) -> dict:
    """Cluster complete six-pollutant hours using log1p-scaled K-Means."""
    complete = hourly.loc[:, list(POLLUTANTS)].dropna()
    if len(complete) < 20:
        raise ValueError("At least 20 complete observations are required for clustering")
    transformed = np.log1p(complete)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(transformed)

    scores = {}
    metrics_by_k = {}
    models = {}
    max_k = min(6, len(complete) - 1)
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(scaled)
        if len(set(km.labels_)) < 2:
            continue
        km_alt = KMeans(n_clusters=k, n_init=20, random_state=123).fit(scaled)
        sil = float(silhouette_score(scaled, km.labels_, sample_size=min(1500, len(complete)), random_state=42))
        ch = float(calinski_harabasz_score(scaled, km.labels_))
        db = float(davies_bouldin_score(scaled, km.labels_))
        ari = float(adjusted_rand_score(km.labels_, km_alt.labels_))
        counts = pd.Series(km.labels_).value_counts().sort_index()
        min_pct = float(counts.min() / len(complete) * 100.0)
        scores[k] = sil
        metrics_by_k[k] = {
            "silhouette": sil,
            "inertia": float(km.inertia_),
            "calinski_harabasz": ch,
            "davies_bouldin": db,
            "seed_stability_ari": ari,
            "min_cluster_pct": min_pct,
        }
        models[k] = km
    if not scores:
        raise ValueError("Insufficient variation for clustering")

    # Avoid degenerate outlier-only clusters (<2% of observations) when possible.
    balanced = [k for k, m in metrics_by_k.items() if m["min_cluster_pct"] >= 2.0]
    pool = balanced if balanced else list(scores.keys())
    k = max(pool, key=lambda key: scores[key])
    km = models[k]

    assigned = complete.assign(cluster=km.labels_)
    profiles = assigned.groupby("cluster")[list(POLLUTANTS)].mean()
    medians = assigned.groupby("cluster")[list(POLLUTANTS)].median()
    counts = assigned["cluster"].value_counts().sort_index()

    aqi = hourly_aqi(hourly).reindex(complete.index)
    dom = dominant_pollutant(hourly).reindex(complete.index)
    cluster_summary = {}
    for cid in sorted(counts.index):
        mask = km.labels_ == cid
        aqi_sub = aqi.loc[mask].dropna()
        dom_sub = dom.loc[mask].dropna()
        cluster_summary[int(cid)] = {
            "count": int(counts.loc[cid]),
            "pct": float(counts.loc[cid] / len(complete) * 100.0),
            "mean_vn_aqi": float(aqi_sub.mean()) if not aqi_sub.empty else None,
            "dominant_pollutant": str(dom_sub.mode().iloc[0]) if not dom_sub.empty else None,
        }

    pca = PCA(n_components=2, random_state=42).fit(scaled)
    coords = pca.transform(scaled)
    plot = pd.DataFrame(
        {"PC1": coords[:, 0], "PC2": coords[:, 1], "cluster": km.labels_},
        index=complete.index,
    )
    plot = plot.sample(n=min(2000, len(plot)), random_state=42)
    return {
        "transform": "log1p",
        "scaler": scaler,
        "model": km,
        "features": list(POLLUTANTS),
        "scores": scores,
        "metrics_by_k": metrics_by_k,
        "k": int(k),
        "profiles": profiles,
        "medians": medians,
        "cluster_summary": cluster_summary,
        "n": int(len(complete)),
        "plot": plot,
        "pca_variance": pca.explained_variance_ratio_.tolist(),
    }


def classify_cluster(bundle: dict, values: dict) -> int:
    """Assign six nonnegative pollutant concentrations to the nearest cluster."""
    frame = pd.DataFrame([values], columns=bundle["features"])
    arr = frame.to_numpy(dtype=float)
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("All six nonnegative concentrations are required")
    transformed = np.log1p(frame) if bundle.get("transform") == "log1p" else frame
    return int(bundle["model"].predict(bundle["scaler"].transform(transformed))[0])


def train_classifier(hourly: pd.DataFrame) -> dict:
    """Train RandomForestClassifier to predict +24h VN_AQI pollution regime."""
    x = feature_frame(hourly, target="vn_aqi")
    aqi = hourly_aqi(hourly)
    y_num = aqi.shift(-24)
    valid = aqi.notna() & y_num.notna()
    x, y = x.loc[valid], y_num.loc[valid].map(aqi_regime)
    if len(x) < 40 or y.nunique() < 2:
        raise ValueError("Insufficient valid VN_AQI regime samples for classification")

    cut_test = x.index[int(len(x) * 0.82)]
    dev_mask = np.asarray(x.index < cut_test - HORIZON)
    test_mask = np.asarray(x.index >= cut_test)
    if dev_mask.sum() < 25 or test_mask.sum() < 5:
        raise ValueError("Insufficient samples after 24-hour purge gap")
    x_dev, y_dev = x.loc[dev_mask], y.loc[dev_mask]
    x_test, y_test = x.loc[test_mask], y.loc[test_mask]
    folds = purged_expanding_folds(x_dev.index, n_folds=4, horizon=HORIZON)
    if not folds:
        raise ValueError("Insufficient observations for TimeSeriesSplit classification CV")

    template = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
    )
    cv_accs, cv_f1w, cv_f1m = [], [], []
    for tr_m, va_m in folds:
        mdl = clone(template)
        mdl.fit(x_dev.iloc[tr_m], y_dev.iloc[tr_m])
        pred = mdl.predict(x_dev.iloc[va_m])
        y_va = y_dev.iloc[va_m].to_numpy()
        cv_accs.append(float(accuracy_score(y_va, pred)))
        _, _, f1w, _ = precision_recall_fscore_support(y_va, pred, average="weighted", zero_division=0)
        _, _, f1m, _ = precision_recall_fscore_support(y_va, pred, average="macro", zero_division=0)
        cv_f1w.append(float(f1w))
        cv_f1m.append(float(f1m))

    model = clone(template)
    model.fit(x_dev, y_dev)
    test_pred = model.predict(x_test)
    test_y = y_test.to_numpy()
    order = [lbl for lbl in ("Tốt", "Trung bình", "Kém trở lên") if lbl in (set(test_y) | set(test_pred) | set(y_dev))]
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(test_y, test_pred, average="weighted", zero_division=0)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(test_y, test_pred, average="macro", zero_division=0)
    cm = confusion_matrix(test_y, test_pred, labels=order).tolist()

    return {
        "model_name": "random_forest_classifier",
        "model": model,
        "features": list(x.columns),
        "classes": order,
        "cv": {
            "n_folds": len(folds),
            "accuracy_mean": float(np.mean(cv_accs)),
            "f1_weighted_mean": float(np.mean(cv_f1w)),
            "f1_macro_mean": float(np.mean(cv_f1m)),
        },
        "test": {
            "n": int(len(test_y)),
            "accuracy": float(accuracy_score(test_y, test_pred)),
            "precision_weighted": float(prec_w),
            "recall_weighted": float(rec_w),
            "f1_weighted": float(f1_w),
            "precision_macro": float(prec_m),
            "recall_macro": float(rec_m),
            "f1_macro": float(f1_m),
            "confusion_matrix": cm,
            "labels": order,
        },
        "feature_importance": _extract_feature_importance(model, list(x.columns)),
        "splits": {
            "cv_strategy": "TimeSeriesSplit_gap_24h",
            "n_folds": len(folds),
            "train_n": int(dev_mask.sum()),
            "test_n": int(test_mask.sum()),
            "test_start": str(cut_test),
        },
    }


def predict_regime(bundle: dict, hourly: pd.DataFrame, origin: pd.Timestamp) -> dict:
    """Predict +24h VN_AQI pollution regime and class probabilities."""
    x = feature_frame(hourly, target="vn_aqi")
    if origin not in x.index:
        raise ValueError("Origin not in hourly grid")
    row = x.loc[[origin], bundle["features"]]
    model = bundle["model"]
    label = str(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    classes = list(model.steps[-1][1].classes_) if hasattr(model, "steps") else list(model.classes_)
    return {
        "regime": label,
        "probabilities": {str(c): float(p) for c, p in zip(classes, probs)},
        "target_time": origin + HORIZON,
    }


def save_bundle(bundle: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def report_bundle(bundle: dict) -> dict:
    excluded = {"model", "scaler", "profiles", "medians", "plot"}
    return {k: v for k, v in bundle.items() if k not in excluded}


def retrain_pipeline(raw_dir: Path = Path("data/raw"), out_dir: Path = Path("artifacts")) -> dict:
    """Train forecast and clustering bundles from raw archive and persist report."""
    hourly, metadata = load_observations(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(out_dir / "hourly_observed.csv")
    metadata["manifest_sha256"] = hashlib.sha256((raw_dir / "manifest.json").read_bytes()).hexdigest()
    metadata["nonmissing_by_parameter"] = {k: int(v) for k, v in hourly.count().items()}
    report = {"data": metadata, "forecasts": {}}
    for target in ("pm25", "vn_aqi"):
        try:
            bundle = train_forecast(hourly, target)
        except ValueError as exc:
            report["forecasts"][target] = {"unavailable": str(exc)}
            continue
        save_bundle(bundle, out_dir / f"{target}.joblib")
        report["forecasts"][target] = report_bundle(bundle)
    try:
        clf_bundle = train_classifier(hourly)
        save_bundle(clf_bundle, out_dir / "rf_classifier.joblib")
        report["classifier"] = report_bundle(clf_bundle)
    except ValueError as exc:
        report["classifier"] = {"unavailable": str(exc)}
    try:
        clusters = train_clusters(hourly)
        save_bundle(clusters, out_dir / "clusters.joblib")
        report["clusters"] = {
            "transform": clusters["transform"],
            "k": clusters["k"],
            "n": clusters["n"],
            "scores": clusters["scores"],
            "metrics_by_k": clusters["metrics_by_k"],
            "cluster_summary": clusters["cluster_summary"],
            "pca_variance": clusters["pca_variance"],
        }
    except ValueError as exc:
        report["clusters"] = {"unavailable": str(exc)}
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
