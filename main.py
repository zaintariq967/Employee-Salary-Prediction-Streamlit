"""
Employee Salary Prediction — Streamlit App
==========================================
Loads the trained GradientBoosting pipeline and provides
a modern, interactive UI for salary prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Salary Predictor | AI Powered",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — Premium Dark + Accent UI
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Global */
    .stApp {
        background: linear-gradient(160deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        color: #e8e8e8;
    }
    /* Hide default Streamlit branding */
    #MainMenu, footer, header {visibility: hidden;}

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #a78bfa !important;
    }

    /* Cards */
    .metric-card {
        background: rgba(255,255,255,0.06);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.25);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(139,92,246,0.25);
    }
    .metric-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #a0a0b8;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #c084fc, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Prediction Result Banner */
    .pred-banner {
        background: linear-gradient(135deg, #7c3aed 0%, #2563eb 100%);
        border-radius: 20px;
        padding: 2.2rem 2.5rem;
        text-align: center;
        box-shadow: 0 12px 40px rgba(124,58,237,0.4);
        margin: 1.5rem 0;
    }
    .pred-banner h2 {
        margin: 0;
        font-size: 1.1rem;
        font-weight: 500;
        opacity: 0.9;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    .pred-banner .salary {
        font-size: 3.2rem;
        font-weight: 800;
        margin: 0.4rem 0 0 0;
        letter-spacing: -1px;
    }

    /* Section headers */
    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #c4b5fd;
        margin: 1.8rem 0 1rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid rgba(167,139,250,0.3);
    }

    /* Info chips */
    .chip {
        display: inline-block;
        background: rgba(167,139,250,0.15);
        border: 1px solid rgba(167,139,250,0.35);
        border-radius: 999px;
        padding: 0.35rem 0.9rem;
        margin: 0.25rem 0.3rem 0.25rem 0;
        font-size: 0.85rem;
        color: #ddd6fe;
    }

    /* Buttons */
    div.stButton > button {
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 2rem;
        font-weight: 600;
        font-size: 1.05rem;
        width: 100%;
        transition: all 0.25s ease;
        box-shadow: 0 4px 20px rgba(124,58,237,0.35);
    }
    div.stButton > button:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 28px rgba(124,58,237,0.55);
    }

    /* Input labels */
    label {
        color: #c4b5fd !important;
        font-weight: 600 !important;
    }

    /* Slider */
    div[data-baseweb="slider"] {
        padding-top: 0.5rem;
    }

    /* Footer */
    .footer {
        text-align: center;
        margin-top: 3rem;
        padding: 1.2rem;
        color: #6b7280;
        font-size: 0.85rem;
        border-top: 1px solid rgba(255,255,255,0.08);
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Constants — Categories from training data
# ─────────────────────────────────────────────
EDUCATION_LEVELS = ["High School", "Bachelor's", "Master's", "PhD"]
JOB_ROLES = [
    "Data Analyst",
    "Data Scientist",
    "DevOps Engineer",
    "Engineering Manager",
    "ML Engineer",
    "Product Manager",
    "QA Engineer",
    "Software Engineer",
    "Systems Administrator",
    "UI/UX Designer",
]
LOCATIONS = [
    "Austin",
    "Bangalore",
    "Boston",
    "Chicago",
    "London",
    "New York",
    "Remote",
    "San Francisco",
    "Seattle",
    "Toronto",
]
COMPANY_SIZES = ["Startup", "Mid-size", "Large Enterprise"]

# ─────────────────────────────────────────────
# Model Loading (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str = "model/best_salary_model.pkl"):
    """Load the full artifact dict containing the pipeline."""
    if not os.path.exists(model_path):
        return None, f"Model file not found: `{model_path}`"
    try:
        with open(model_path, "rb") as f:
            artifact = pickle.load(f)
        return artifact, None
    except Exception as e:
        return None, f"Error loading model: {e}"


# ─────────────────────────────────────────────
# Helper: format currency
# ─────────────────────────────────────────────
def fmt_salary(value: float) -> str:
    return f"${value:,.0f}"


# ─────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────
def main():
    # ── Header ──
    st.markdown("""
    <div style="text-align:center; padding: 0.5rem 0 1.5rem 0;">
        <h1 style="font-size:2.6rem; font-weight:800; margin:0;
                   background: linear-gradient(90deg,#c084fc,#60a5fa);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            💰 Employee Salary Predictor
        </h1>
        <p style="color:#a0a0b8; font-size:1.1rem; margin-top:0.4rem;">
            AI-powered salary estimation using Gradient Boosting Regression
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load Model ──
    # Prefer the model/ folder (where you placed the .pkl files)
    possible_paths = [
        "model/best_salary_model.pkl",
        str(Path(__file__).parent / "model" / "best_salary_model.pkl"),
        "models/best_salary_model.pkl",
        "best_salary_model.pkl",
    ]
    artifact, err = None, None
    for p in possible_paths:
        artifact, err = load_model(p)
        if artifact is not None:
            break

    if artifact is None:
        st.error(
            f"""
            ❌ **Could not load the model.**

            {err or 'File not found.'}

            Please place `best_salary_model.pkl` inside a folder named **`model/`**
            next to `main.py` (i.e. `model/best_salary_model.pkl`) and restart the app.
            """
        )
        st.stop()

    model = artifact["Best Model"]          # full Pipeline
    model_name = artifact.get("Best Model Name", "GradientBoosting")
    test_r2 = artifact.get("Test R2", 0.7867)

    # ── Sidebar Inputs ──
    with st.sidebar:
        st.markdown("## 🎛️ Employee Profile")
        st.markdown("---")

        years_exp = st.slider(
            "Years of Experience",
            min_value=0.0,
            max_value=30.0,
            value=5.0,
            step=0.5,
            help="Total years of professional experience",
        )

        education = st.selectbox(
            "Education Level",
            options=EDUCATION_LEVELS,
            index=1,  # Bachelor's default
        )

        job_role = st.selectbox(
            "Job Role",
            options=JOB_ROLES,
            index=JOB_ROLES.index("Software Engineer") if "Software Engineer" in JOB_ROLES else 0,
        )

        location = st.selectbox(
            "Location",
            options=LOCATIONS,
            index=LOCATIONS.index("Remote") if "Remote" in LOCATIONS else 0,
        )

        company_size = st.selectbox(
            "Company Size",
            options=COMPANY_SIZES,
            index=1,  # Mid-size
        )

        st.markdown("---")
        predict_btn = st.button("🚀 Predict Salary", use_container_width=True)

        st.markdown("---")
        st.markdown(
            f"""
            <div style="font-size:0.8rem; color:#888;">
                <b>Model:</b> {model_name}<br>
                <b>Test R²:</b> {test_r2:.4f}<br>
                <b>Test RMSE:</b> ~$43,040
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Main Content ──
    col_left, col_right = st.columns([1.1, 0.9])

    with col_left:
        st.markdown('<div class="section-title">📋 Selected Profile</div>', unsafe_allow_html=True)

        # Profile chips
        chips_html = f"""
        <div style="margin-bottom:1.2rem;">
            <span class="chip">⏳ {years_exp} yrs experience</span>
            <span class="chip">🎓 {education}</span>
            <span class="chip">💼 {job_role}</span>
            <span class="chip">📍 {location}</span>
            <span class="chip">🏢 {company_size}</span>
        </div>
        """
        st.markdown(chips_html, unsafe_allow_html=True)

        # Prediction area
        if predict_btn:
            input_df = pd.DataFrame({
                "years_experience": [years_exp],
                "education_level": [education],
                "job_role": [job_role],
                "location": [location],
                "company_size": [company_size],
            })

            try:
                prediction = model.predict(input_df)[0]
                prediction = max(0, prediction)  # safety floor

                # Banner
                st.markdown(f"""
                <div class="pred-banner">
                    <h2>Estimated Annual Salary</h2>
                    <p class="salary">{fmt_salary(prediction)}</p>
                    <p style="opacity:0.85; margin:0.3rem 0 0 0; font-size:0.95rem;">
                        Based on {model_name} • R² = {test_r2:.2%}
                    </p>
                </div>
                """, unsafe_allow_html=True)

                # Confidence / range heuristic (using known MAE ≈ 21.8k)
                mae = 21830
                low = max(0, prediction - mae)
                high = prediction + mae

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Lower Estimate</div>
                        <div class="metric-value" style="font-size:1.5rem;">{fmt_salary(low)}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with m2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Point Prediction</div>
                        <div class="metric-value" style="font-size:1.5rem;">{fmt_salary(prediction)}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with m3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Upper Estimate</div>
                        <div class="metric-value" style="font-size:1.5rem;">{fmt_salary(high)}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.info(
                    "📌 The lower/upper range is an approximate ±MAE band "
                    "(Mean Absolute Error ≈ $21,830 from the test set). "
                    "Actual offers can vary based on company, negotiation, and market conditions."
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")
        else:
            st.markdown("""
            <div style="background:rgba(255,255,255,0.04); border-radius:16px;
                        padding:2.5rem; text-align:center; border:1px dashed rgba(167,139,250,0.3);">
                <p style="font-size:1.3rem; color:#a78bfa; margin:0;">👈 Configure the profile in the sidebar</p>
                <p style="color:#888; margin-top:0.5rem;">then click <b>Predict Salary</b></p>
            </div>
            """, unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-title">📊 Model Insights</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Best Model</div>
            <div class="metric-value" style="font-size:1.4rem;">{model_name}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Test R² Score</div>
            <div class="metric-value" style="font-size:1.4rem;">{test_r2:.4f}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Test RMSE</div>
            <div class="metric-value" style="font-size:1.4rem;">$43,040</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Test MAE</div>
            <div class="metric-value" style="font-size:1.4rem;">$21,830</div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("ℹ️ How it works", expanded=False):
            st.markdown("""
            **Pipeline steps**
            1. **StandardScaler** on `years_experience`
            2. **OneHotEncoder** on education, job role, location & company size
            3. **GradientBoostingRegressor** (300 trees, lr=0.05, max_depth=5)

            The model was trained on ~980 cleaned employee records and selected
            as the best among 12 regressors by Test R².
            """)

        with st.expander("📈 Feature influence (qualitative)", expanded=False):
            st.markdown("""
            From EDA & model behaviour:
            - **Years of Experience** → strongest positive driver
            - **Job Role** → Engineering Manager & ML Engineer rank highest
            - **Education** → PhD / Master's > Bachelor's > High School
            - **Location** → SF, NY, Remote tend to pay more
            - **Company Size** → milder effect; Large Enterprise often higher
            """)

    # ── Footer ──
    st.markdown("""
    <div class="footer">
        Built with Streamlit · Model: GradientBoosting · Data cleaned & validated from employee salary dataset
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()