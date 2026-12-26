"""Minimal native Streamlit view delegating all logic to AirQualityViewModel."""
import streamlit as st

from aqsystem.model import POLLUTANTS, category
from aqsystem.viewmodel import MODEL_LABELS, PARAMETER_LABELS, AirQualityViewModel

st.set_page_config(page_title="Quan trắc không khí Hà Nội", layout="wide")


@st.cache_resource
def get_viewmodel() -> AirQualityViewModel:
    return AirQualityViewModel()


def _tab_data(vm: AirQualityViewModel):
    snap = vm.latest_snapshot()
    c1, c2, c3, c4 = st.columns(4)
    pm_d = snap["pm25"]["delta_24h"]
    c1.metric("PM2.5 mới nhất", f"{snap['pm25']['value']:.1f} µg/m³" if snap["pm25"]["value"] is not None else "—",
              f"{pm_d:+.1f} so với -24h" if pm_d is not None else None, delta_color="off")
    c2.metric("VN_AQI mới nhất", f"{snap['vn_aqi']['value']:.0f}" if snap["vn_aqi"]["value"] is not None else "—",
              snap["vn_aqi"]["category"], delta_color="off", delta_arrow="off")
    c3.metric("Độ phủ quan trắc", f"{snap['coverage_pct']:.1f}%", f"{snap['observed_hours']:,}/{snap['grid_hours']:,} giờ",
              delta_color="off", delta_arrow="off")
    c4.metric("Cụm K-Means", str(snap["cluster_k"] or "—"), f"PM2.5: {snap['pm25_model'] or '—'}",
              delta_color="off", delta_arrow="off")
    if snap["vn_aqi"].get("health_advisory"):
        st.caption(f"Khuyến nghị sức khỏe tham khảo (VN_AQI {snap['vn_aqi']['category']}): {snap['vn_aqi']['health_advisory']}")

    col_p, col_d = st.columns(2)
    param = col_p.selectbox("Thông số", [*POLLUTANTS, "vn_aqi"], format_func=lambda p: PARAMETER_LABELS[p])
    days = col_d.slider("Số ngày gần nhất", 7, 365, 90)
    st_ = vm.window_stats(param, days)
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Trung bình", f"{st_['mean']:.1f}" if st_["mean"] is not None else "—")
    s2.metric("Trung vị", f"{st_['median']:.1f}" if st_["median"] is not None else "—")
    s3.metric("Cao nhất", f"{st_['max']:.1f}" if st_["max"] is not None else "—")
    s4.metric("Thấp nhất", f"{st_['min']:.1f}" if st_["min"] is not None else "—")
    s5.metric("Độ phủ cửa sổ", f"{st_['coverage_pct']:.1f}%")
    st.line_chart(vm.chart_data(param, days))

    st.subheader("Chất lượng dữ liệu (QA)")
    st.dataframe(vm.qa_table(), hide_index=True, width="stretch")
    dom = vm.dominant_table()
    if not dom.empty:
        st.caption(f"Phân bố chất trội trên {snap['aqi_hours']:,} giờ đủ 6 thông số tính VN_AQI:")
        st.dataframe(dom, hide_index=True, width="stretch")
    with st.expander(f"Bảng dữ liệu {days} ngày gần nhất"):
        st.dataframe(vm.observation_table(days), width="stretch")
        st.download_button("Tải CSV đầy đủ", vm.observations_csv_bytes(), "hourly_observed.csv", "text/csv")


def _tab_forecast(vm: AirQualityViewModel):
    target = st.selectbox("Mục tiêu", ["pm25", "vn_aqi"], format_func=lambda x: "PM2.5 (µg/m³)" if x == "pm25" else "VN_AQI (đủ 6 chất)")
    unit = "µg/m³" if target == "pm25" else "điểm"
    origins = vm.available_origins(target)
    if not origins:
        st.warning("Chưa có mô hình phù hợp. Hãy huấn luyện lại ở tab Hệ thống.")
    else:
        origin = st.selectbox("Thời điểm gốc (giờ Việt Nam, tập Test)", origins, format_func=vm.format_time)
        d = vm.forecast_detail(target, origin)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Dự báo {vm.format_time(d['target_time'])}", f"{d['value']:.1f} {unit}",
                  f"{d['value'] - d['origin_value']:+.1f} so với gốc", delta_color="off")
        c2.metric("Khoảng Conformal 90%", f"{d['lower']:.1f} – {d['upper']:.1f}", d["interval_mode"], delta_color="off", delta_arrow="off")
        if target == "vn_aqi":
            c3.metric("Mức dự báo", category(d["value"]))
        else:
            c3.metric("Thực tế +24h", f"{d['actual_value']:.1f} {unit}" if d["actual_value"] is not None else "Chưa có")
        c4.metric("Bao phủ Test", f"{d['test_coverage']:.1%}", MODEL_LABELS.get(d["model"], d["model"]), delta_color="off", delta_arrow="off")
        if d.get("health_advisory"):
            st.info(f"Khuyến nghị sức khỏe tham khảo ({category(d['value'])}): {d['health_advisory']}")
        if d["actual_value"] is not None:
            st.caption(f"Đối chiếu hồi cứu: Gốc = {d['origin_value']:.1f} · Thực tế +24h = {d['actual_value']:.1f} · "
                       f"Sai số (DB−TT) = {d['error']:+.1f} · Trong khoảng: {'Có' if d['in_interval'] else 'Không'}.")
        st.line_chart(d["history"])
        if target == "vn_aqi":
            clf_info = vm.classifier_details()
            reg = vm.regime_prediction(origin)
            if clf_info and "test" in clf_info and reg:
                with st.expander("Phân lớp chế độ ô nhiễm +24h (RandomForestClassifier)"):
                    t_ = clf_info["test"]
                    st.write(f"Dự báo mức: **{reg['regime']}** · Accuracy Test: **{t_['accuracy']:.1%}** · "
                             f"F1 (weighted): **{t_['f1_weighted']:.3f}** · F1 (macro): **{t_['f1_macro']:.3f}**")
                    st.write({k: f"{v:.1%}" for k, v in reg["probabilities"].items()})
                    st.dataframe(clf_info["confusion_matrix"], width="stretch")

        with st.expander("Kịch bản giả lập (+24h)"):
            st.caption("Để trống nếu muốn giữ nguyên trạng thái thiếu dữ liệu (imputer của mô hình tự xử lý).")
            values, cols = {}, st.columns(3)
            for idx, p in enumerate(POLLUTANTS):
                obs = d["origin_values"][p]
                label = PARAMETER_LABELS[p] + (" (gốc thiếu)" if obs is None else "")
                values[p] = cols[idx % 3].number_input(label, min_value=0.0, value=obs, step=0.1, format="%.2f",
                                                       key=f"sc_{target}_{origin}_{p}")
            if st.button("Tính giả lập"):
                try:
                    sim = vm.scenario(target, origin, values)
                    st.write(f"Gốc: **{d['value']:.1f}** → Giả lập: **{sim:.1f} {unit}** (chênh lệch **{sim - d['value']:+.1f}**)"
                             + (f" — Mức: **{category(sim)}**" if target == "vn_aqi" else ""))
                except ValueError as exc:
                    st.warning(str(exc))

    ev = vm.forecast_evaluation(target)
    if not ev or "unavailable" in ev:
        st.info((ev or {}).get("unavailable", "Chưa có báo cáo đánh giá khớp với dữ liệu."))
        return
    st.divider()
    st.subheader(f"Đánh giá mô hình ({ev['model_label']})")
    sp = ev["splits"]
    st.caption(f"Chiến lược: {sp.get('cv_strategy', '')} ({sp.get('n_folds', 0)} folds, purge {sp.get('purge_hours', 24)}h) · "
               f"Train={sp.get('train_n', 0):,} · Test={sp.get('test_n', 0):,} (từ {vm.format_iso_time(sp.get('test_start'))}) · "
               f"Bao phủ khoảng Test={ev['test_coverage']:.1%} (độ rộng TB {ev['test_mean_width']:.1f}).")
    st.dataframe(ev["model_comparison"], hide_index=True, width="stretch")
    c_l, c_r = st.columns(2)
    c_l.bar_chart(ev["mae_chart"])
    if not ev["monthly_chart"].empty:
        c_r.bar_chart(ev["monthly_chart"])
    with st.expander("Kiểm định chéo theo fold, Conformal & phân tầng"):
        st.write("**Khoảng dự báo Conformal (90%)**")
        st.dataframe(ev["interval_table"], hide_index=True, width="stretch")
        st.write("**Kết quả từng fold CV**")
        st.dataframe(ev["cv_folds"], hide_index=True, width="stretch")
        if ev["threshold_table"] is not None:
            st.write("**Phát hiện vượt ngưỡng VN_AQI (>100, >150, >200)**")
            st.dataframe(ev["threshold_table"], hide_index=True, width="stretch")
        st.write("**Theo khung giờ & mức giá trị (Test)**")
        st.dataframe(ev["hour_table"], hide_index=True, width="stretch")
        st.dataframe(ev["level_table"], hide_index=True, width="stretch")
        if not ev["monthly_table"].empty:
            st.dataframe(ev["monthly_table"], hide_index=True, width="stretch")
    with st.expander("Độ quan trọng đặc trưng & JSON gốc"):
        if not ev["feature_importance"].empty:
            st.dataframe(ev["feature_importance"], hide_index=True, width="stretch")
        st.write(f"Tổng số đặc trưng ({len(ev['features'])}): " + ", ".join(f"`{f}`" for f in ev["features"]))
        st.json(ev["raw_report"])


def _tab_cluster(vm: AirQualityViewModel):
    cd = vm.cluster_details()
    if cd is None:
        st.warning(vm.report.get("clusters", {}).get("unavailable", "Chưa có mô hình phân cụm."))
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Số cụm K", str(cd["k"]), f"Biến đổi: {cd['transform']}", delta_color="off", delta_arrow="off")
    c2.metric("Mẫu đủ 6 chất", f"{cd['n']:,}")
    c3.metric("Phương sai PCA 2D", f"{sum(cd['pca_variance']):.1%}")
    p_col, s_col = st.columns([1.4, 1])
    p_col.scatter_chart(cd["plot"], x="PC1", y="PC2", color="cluster")
    s_col.caption("Silhouette theo K")
    s_col.bar_chart(cd["scores_chart"])
    if not cd["elbow_chart"].empty:
        s_col.caption("Elbow — Inertia (WCSS) theo K")
        s_col.line_chart(cd["elbow_chart"])
    st.dataframe(cd["summary"], hide_index=True, width="stretch")
    st.write("**Trung bình từng cụm (µg/m³)**")
    st.dataframe(cd["profiles"], width="stretch")
    with st.expander("Chỉ số chọn K & trung vị từng cụm"):
        st.dataframe(cd["metrics_by_k"], hide_index=True, width="stretch")
        if cd["medians"] is not None:
            st.dataframe(cd["medians"], width="stretch")
    st.subheader("Phân cụm mẫu mới")
    vals, cols = {}, st.columns(3)
    for idx, p in enumerate(POLLUTANTS):
        vals[p] = cols[idx % 3].number_input(PARAMETER_LABELS[p], min_value=0.0, value=10.0, step=0.5, format="%.2f", key=f"cl_{p}")
    if st.button("Phân cụm"):
        try:
            cid = vm.cluster(vals)
            st.success(f"Thuộc **Cụm {cid}**")
            comp = vm.cluster_comparison(cid, vals)
            if comp is not None:
                st.dataframe(comp, hide_index=True, width="stretch")
        except (OSError, ValueError) as exc:
            st.warning(str(exc))


def _tab_system(vm: AirQualityViewModel):
    start_s, end_s = vm.data_range()
    st.write(f"Trạm OpenAQ **{vm.metadata['location_id']}** · {start_s} → {end_s} · "
             f"Hợp lệ: **{vm.metadata['source_rows']:,}** · Loại bỏ: **{vm.metadata['rejected_rows']:,}** · "
             f"Trùng lặp đã lọc: **{vm.metadata.get('exact_duplicates_dropped', 0):,}**")
    st.write("SHA-256 `manifest.json` khớp `report.json`:", "Có" if vm.manifest_matches else "Không")
    st.json(vm.metadata.get("rejected_by_reason", {}))
    c1, c2, c3 = st.columns(3)
    if c1.button("Tải lại từ đĩa"):
        st.cache_resource.clear()
        st.rerun()
    if c2.button("Huấn luyện lại mô hình"):
        with st.spinner("Đang huấn luyện và đánh giá..."):
            vm.retrain()
            st.cache_resource.clear()
            st.rerun()
    c3.download_button("Tải report.json", vm.report_json_bytes(), "report.json", "application/json", disabled=not bool(vm.report))
    st.code(f".\\.venv\\Scripts\\python.exe tools\\fetch_openaq.py --location {vm.metadata['location_id']} --start 2024-01-29 --end 2026-12-20\n.\\.venv\\Scripts\\python.exe -m aqsystem.cli", language="powershell")
    with st.expander(f"Manifest ({len(vm.manifest.get('files', []))} tệp)"):
        st.dataframe(vm.manifest_files_table(), hide_index=True, width="stretch")


def main():
    st.title("Quan trắc và dự báo chất lượng không khí")
    try:
        vm = get_viewmodel()
    except (OSError, ValueError) as exc:
        st.error(f"Không đọc được dữ liệu. Xem README. Chi tiết: {exc}")
        return
    st.caption(f"OpenAQ · Trạm {vm.metadata['location_id']} · Dữ liệu hồi cứu, chưa gồm khí tượng; không phải cảnh báo chính thức.")
    t1, t2, t3, t4 = st.tabs(["Dữ liệu & QA", "Dự báo +24h", "Phân cụm", "Hệ thống"])
    with t1:
        _tab_data(vm)
    with t2:
        _tab_forecast(vm)
    with t3:
        _tab_cluster(vm)
    with t4:
        _tab_system(vm)


if __name__ == "__main__":
    main()
