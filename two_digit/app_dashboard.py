"""Read-only Streamlit dashboard for experiment artifacts produced by the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import f1_score


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "flow_experiment"

st.set_page_config(page_title="Benford + ML | Thesis Results", layout="wide")
st.title("داشبورد نتایج بازتولیدپذیر پایان‌نامه")
st.caption("این صفحه فقط خروجی اجرای خط لوله را نمایش می‌دهد؛ سیاست WAF یا نتیجهٔ جدیدی تولید نمی‌کند.")

results_dir = Path(st.sidebar.text_input("مسیر پوشهٔ نتایج", str(DEFAULT_RESULTS)))
metrics_path = results_dir / "grouped_oof_metrics.csv"
predictions_path = results_dir / "grouped_oof_predictions.csv"
config_path = results_dir / "experiment_config.json"

if not metrics_path.exists() or not predictions_path.exists():
    st.info("هنوز خروجی آزمایش پیدا نشد. ابتدا `python run_flow_experiment.py` را اجرا کنید.")
    st.stop()

metrics = pd.read_csv(metrics_path)
predictions = pd.read_csv(predictions_path)
st.subheader("مقایسهٔ بازنمایی‌ها در اعتبارسنجی گروهی")
metric_columns = [
    column
    for column in ["representation", "f1", "average_precision", "precision", "recall", "fpr", "f1_ci_low", "f1_ci_high"]
    if column in metrics.columns
]
st.dataframe(metrics[metric_columns].sort_values("f1", ascending=False), use_container_width=True, hide_index=True)

chart_columns = [column for column in ["f1", "average_precision"] if column in metrics.columns]
if chart_columns:
    st.bar_chart(metrics.set_index("representation")[chart_columns])

selected = st.selectbox("بازنمایی برای بررسی", metrics["representation"].tolist())
chosen = predictions.loc[predictions["representation"] == selected].copy()
if not chosen.empty:
    source_summary = (
        chosen.groupby("source_file", as_index=False)
        .apply(
            lambda frame: pd.Series(
                {
                    "n_windows": len(frame),
                    "attack_window_share": frame["target"].mean(),
                    "alert_share": frame["prediction"].mean(),
                    "f1": f1_score(frame["target"], frame["prediction"], zero_division=0),
                }
            ),
            include_groups=False,
        )
        .reset_index(drop=True)
    )
    st.subheader("بررسی فایل‌های منبع")
    st.dataframe(source_summary.sort_values("f1"), use_container_width=True, hide_index=True)

if config_path.exists():
    st.subheader("تنظیمات ثبت‌شدهٔ اجرا")
    st.json(json.loads(config_path.read_text(encoding="utf-8")))

external_metrics = results_dir / "external_transfer_metrics.csv"
if external_metrics.exists():
    st.subheader("آزمون انتقال ثابت خارجی")
    st.dataframe(pd.read_csv(external_metrics), use_container_width=True, hide_index=True)
