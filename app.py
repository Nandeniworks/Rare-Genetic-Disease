import base64
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BUNDLE_PATH = Path("artifacts/screening_bundle.joblib")
TEMPLATE_PATH = Path("synthetic_demo_input_template.csv")
BG_IMAGE_PATH = Path("assets/bg_dna.jpg")
TARGET_COL = "rare_genetic_disorder"

st.set_page_config(page_title="Rare Genetic Disease Class-Imbalance Demo", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE_PATH)


def get_bg_base64() -> str:
    if BG_IMAGE_PATH.exists():
        return base64.b64encode(BG_IMAGE_PATH.read_bytes()).decode("utf-8")
    return ""


def score_dataframe(df: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, bool]:
    """Validate columns, exclude target column if present, and return prediction table."""
    if df.empty:
        raise ValueError("The uploaded CSV has no rows. Please upload a table with at least one record.")

    had_target = TARGET_COL in df.columns
    input_df = df.drop(columns=[TARGET_COL], errors="ignore")

    expected_cols = bundle["feature_columns"]
    missing_cols = [col for col in expected_cols if col not in input_df.columns]
    if missing_cols:
        raise ValueError(
            "This CSV is missing required feature columns: "
            + ", ".join(missing_cols)
            + ". Please download `synthetic_demo_input_template.csv` and use those column names."
        )

    X_input = input_df[expected_cols].copy()
    X_proc = bundle["preprocessor"].transform(X_input)
    scores = bundle["model"].predict_proba(X_proc)[:, 1]
    preds = (scores >= bundle["threshold"]).astype(int)

    record_ids = df["record_id"].values if "record_id" in df.columns else [f"Row {i}" for i in range(1, len(df) + 1)]
    results = pd.DataFrame(
        {
            "Record": record_ids,
            "Model score": scores.round(4),
            "Prediction": ["Simulated case (1)" if p == 1 else "Simulated control (0)" for p in preds],
        }
    )
    return results, had_target


def render_predictions_table(results: pd.DataFrame) -> str:
    """Render a high-contrast dark-slate HTML table for crisp visibility."""
    rows_html = []
    for _, row in results.iterrows():
        is_case = row["Prediction"] == "Simulated case (1)"
        badge_cls = "badge-case" if is_case else "badge-ctrl"
        rows_html.append(
            f"<tr>"
            f"<td>{row['Record']}</td>"
            f"<td>{row['Model score']:.4f}</td>"
            f'<td><span class="{badge_cls}">{row["Prediction"]}</span></td>'
            f"</tr>"
        )
    return (
        '<table class="pred-table">'
        "<thead><tr><th>Record</th><th>Model score</th><th>Prediction</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )


def inject_styles() -> None:
    bg_b64 = get_bg_base64()
    if bg_b64:
        bg_css = (
            f'background-image: linear-gradient(rgba(215, 230, 232, 0.25), rgba(215, 230, 232, 0.35)), '
            f'url("data:image/jpeg;base64,{bg_b64}"); '
            f"background-size: cover; background-position: center; background-attachment: fixed;"
        )
    else:
        bg_css = "background: linear-gradient(160deg, #9DB8BC 0%, #B7CED1 100%);"

    st.markdown(
        f"""
        <style>
        .stApp {{
            {bg_css}
            color: #F1F5F9;
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        .block-container {{
            max-width: 1000px;
            padding-top: 3.2rem;
            padding-bottom: 3rem;
        }}
        /* Hero card: darker than background for strong contrast */
        .hero-card {{
            background: rgba(16, 30, 37, 0.90);
            backdrop-filter: blur(12px);
            border: 1.5px solid #4E727D;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(10, 20, 26, 0.22);
        }}
        .demo-title {{
            font-size: 2rem;
            font-weight: 800;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin-bottom: 0.55rem;
        }}
        .demo-banner {{
            display: inline-block;
            background-color: rgba(243, 224, 181, 0.16);
            color: #F6DFB0;
            border: 1px solid rgba(243, 224, 181, 0.45);
            border-radius: 999px;
            padding: 0.25rem 0.9rem;
            font-size: 0.84rem;
            font-weight: 650;
            margin-bottom: 0.65rem;
        }}
        .demo-subtitle {{
            color: #CBD5E1;
            font-size: 1rem;
            margin: 0;
        }}
        /* Dark slate cards for Step 1, Step 2, Predictions (targeted by explicit container keys) */
        .st-key-card_sample,
        .st-key-card_run,
        .st-key-card_pred {{
            background: rgba(16, 30, 37, 0.92) !important;
            backdrop-filter: blur(12px);
            border: 1.5px solid #4E727D !important;
            border-radius: 14px !important;
            padding: 1rem 1.15rem !important;
            box-shadow: 0 8px 24px rgba(10, 20, 26, 0.28);
        }}
        .st-key-card_sample,
        .st-key-card_run {{
            min-height: 205px;
        }}
        .step-title {{
            font-size: 1.05rem;
            font-weight: 750;
            color: #F8FAFC;
            padding-bottom: 0.5rem;
            margin-bottom: 0.75rem;
            border-bottom: 1.5px solid #35505B;
        }}
        div[data-testid="stCaptionContainer"] p,
        .stMarkdown p {{
            color: #CBD5E1 !important;
        }}
        /* Dark-slate file uploader dropzone */
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: #1A2F39 !important;
            border: 1.5px dashed #6C939F !important;
            border-radius: 10px !important;
            color: #E2E8F0 !important;
        }}
        section[data-testid="stFileUploaderDropzone"] * {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stFileUploaderDropzone"] button {{
            background-color: #294654 !important;
            border: 1.5px solid #6C939F !important;
            color: #F8FAFC !important;
            font-weight: 700 !important;
        }}
        /* Uploaded file chip inside uploader: dark background + bright text */
        div[data-testid="stFileUploaderFile"],
        div[data-testid="stFileUploaderFile"] > div {{
            background-color: #223A46 !important;
            border: 1px solid #4E727D !important;
            border-radius: 8px !important;
        }}
        div[data-testid="stFileUploaderFile"] *,
        div[data-testid="stFileUploaderFileName"],
        div[data-testid="stFileUploaderFile"] small {{
            color: #F8FAFC !important;
        }}
        /* KPI cards: darker muted tones */
        .kpi-card {{
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            border: 1.5px solid #3B5964;
        }}
        .kpi-sage {{ background-color: #1D3532; border-color: #426E66; }}
        .kpi-blue {{ background-color: #1B3042; border-color: #436A8C; }}
        .kpi-lav  {{ background-color: #2B273D; border-color: #635985; }}
        .kpi-label {{
            font-size: 0.86rem;
            font-weight: 650;
            color: #CBD5E1;
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            color: #FFFFFF;
        }}
        /* High-contrast Predictions Table */
        .pred-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 0.5rem 0 0.85rem 0;
            background-color: #0F1E25;
            border: 1.5px solid #3B5964;
            border-radius: 10px;
            overflow: hidden;
            font-size: 0.94rem;
        }}
        .pred-table th {{
            background-color: #0A151A;
            color: #E2E8F0;
            text-align: left;
            padding: 0.7rem 0.9rem;
            font-weight: 700;
            border-bottom: 1.5px solid #35505B;
        }}
        .pred-table td {{
            padding: 0.65rem 0.9rem;
            color: #F8FAFC;
            border-bottom: 1px solid #223842;
        }}
        .pred-table tr:nth-child(even) td {{
            background-color: #14262F;
        }}
        .badge-case {{
            display: inline-block;
            background-color: #4C381A;
            color: #FDE68A;
            border: 1px solid #926B2E;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.82rem;
            font-weight: 700;
        }}
        .badge-ctrl {{
            display: inline-block;
            background-color: #1D3B36;
            color: #A7F3D0;
            border: 1px solid #3B7369;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.82rem;
            font-weight: 650;
        }}
        .legend-text {{
            font-size: 0.84rem;
            font-weight: 600;
            color: #94A3B8;
            margin-top: 0.5rem;
        }}
        /* Buttons */
        div[data-testid="stButton"] > button[kind="primary"] {{
            background-color: #3E7B88 !important;
            border: 1.5px solid #63A3B0 !important;
            color: #FFFFFF !important;
            border-radius: 999px;
            font-weight: 700;
        }}
        div[data-testid="stButton"] > button[kind="primary"]:hover {{
            background-color: #326671 !important;
        }}
        div[data-testid="stDownloadButton"] > button {{
            background-color: #213B47 !important;
            border: 1.5px solid #4E727D !important;
            color: #F8FAFC !important;
            border-radius: 999px;
            font-weight: 700;
        }}
        div[data-testid="stDownloadButton"] > button:hover {{
            background-color: #2B4C5B !important;
        }}
        /* Expander (lock dark background across normal, hover, focus, and open states) */
        div[data-testid="stExpander"],
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary:hover,
        div[data-testid="stExpander"] summary:focus,
        div[data-testid="stExpander"] summary:active {{
            background-color: rgba(16, 30, 37, 0.92) !important;
            color: #F8FAFC !important;
            border-radius: 12px !important;
        }}
        div[data-testid="stExpander"] {{
            border: 1.5px solid #4E727D !important;
        }}
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary * {{
            color: #F8FAFC !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()

    st.markdown(
        """
        <div class="hero-card">
            <div class="demo-title">Rare Genetic Disease Class-Imbalance Demo</div>
            <div class="demo-banner">SIMULATED DATA · Educational demonstration only · Not a medical tool</div>
            <p class="demo-subtitle">
                Upload a table of records and the model guesses <strong>simulated case</strong> or
                <strong>simulated control</strong> for each row.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not BUNDLE_PATH.exists():
        st.error("The saved model file (`artifacts/screening_bundle.joblib`) was not found. Run `rare_disease_screening.ipynb` first.")
        return

    bundle = load_bundle()
    metrics = bundle["test_metrics"]

    # Two balanced step cards side by side
    col_left, col_right = st.columns([1, 1.85], gap="medium")

    with col_left:
        with st.container(border=True, key="card_sample"):
            st.markdown('<div class="step-title">1. Sample input</div>', unsafe_allow_html=True)
            if TEMPLATE_PATH.exists():
                st.download_button(
                    label="Download demo template",
                    data=TEMPLATE_PATH.read_bytes(),
                    file_name="synthetic_demo_input_template.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            st.caption("10 example rows · answer column omitted")

    with col_right:
        with st.container(border=True, key="card_run"):
            st.markdown('<div class="step-title">2. Run the model</div>', unsafe_allow_html=True)
            up_col, btn_col = st.columns([2.2, 1], vertical_alignment="center")
            with up_col:
                uploaded_file = st.file_uploader(
                    "Upload a CSV file (or leave empty to test the demo template)",
                    type=["csv"],
                    label_visibility="collapsed",
                )
            with btn_col:
                run_clicked = st.button("Run predictions", type="primary", use_container_width=True)

    st.write("")

    # Predictions card
    with st.container(border=True, key="card_pred"):
        st.markdown('<div class="step-title">Predictions</div>', unsafe_allow_html=True)
        results = None
        had_target = False
        error_msg = None

        if run_clicked:
            if uploaded_file is not None:
                try:
                    raw_df = pd.read_csv(uploaded_file)
                except Exception:
                    error_msg = "Could not read the uploaded file as a CSV. Please check the file format and try again."
                    raw_df = None
            elif TEMPLATE_PATH.exists():
                raw_df = pd.read_csv(TEMPLATE_PATH)
                st.caption("Running on the included `synthetic_demo_input_template.csv`.")
            else:
                error_msg = "Please upload a CSV file first."
                raw_df = None

            if raw_df is not None:
                try:
                    results, had_target = score_dataframe(raw_df, bundle)
                except ValueError as err:
                    error_msg = str(err)

        if error_msg:
            st.error(error_msg)

        if results is not None:
            if had_target:
                st.info(f"Note: `{TARGET_COL}` was excluded from the inputs and not used for prediction.")
            rows_checked = str(len(results))
            cases_count = str(int((results["Prediction"] == "Simulated case (1)").sum()))
            controls_count = str(int((results["Prediction"] == "Simulated control (0)").sum()))
        else:
            rows_checked = "—"
            cases_count = "—"
            controls_count = "—"

        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            st.markdown(
                f'<div class="kpi-card kpi-sage"><div class="kpi-label">Rows checked</div>'
                f'<div class="kpi-value">{rows_checked}</div></div>',
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f'<div class="kpi-card kpi-blue"><div class="kpi-label">Guessed cases</div>'
                f'<div class="kpi-value">{cases_count}</div></div>',
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f'<div class="kpi-card kpi-lav"><div class="kpi-label">Guessed controls</div>'
                f'<div class="kpi-value">{controls_count}</div></div>',
                unsafe_allow_html=True,
            )

        st.write("")
        if results is not None:
            st.markdown(render_predictions_table(results), unsafe_allow_html=True)
            st.download_button(
                label="Download predictions CSV",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="simulated_predictions.csv",
                mime="text/csv",
            )
        else:
            st.caption("Upload a CSV (or click **Run predictions** to test the sample template) to see predictions.")

        st.markdown('<div class="legend-text">1 = simulated case · 0 = simulated control</div>', unsafe_allow_html=True)

    st.write("")

    # Collapsed Model Details
    with st.expander("Model details", expanded=False):
        st.caption("Results from simulated data (held-out synthetic test split of 10,000 records; not real clinical performance).")
        d1, d2 = st.columns(2)
        with d1:
            st.write(f"- **Selected strategy:** {bundle['strategy_name']}")
            st.write(f"- **Decision threshold (validation-tuned):** {bundle['threshold']:.4f}")
            st.write(f"- **Precision (simulated test):** {metrics['precision']:.4f}")
            st.write(f"- **Recall (simulated test):** {metrics['recall']:.4f}")
        with d2:
            st.write(f"- **F1 Score (simulated test):** {metrics['f1']:.4f}")
            st.write(f"- **False-Positive Rate (simulated test):** {metrics['fpr']:.4f}")
            st.write(f"- **PR-AUC (simulated test):** {metrics['pr_auc']:.4f}")
            st.write(f"- **ROC-AUC (simulated test):** {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
