import streamlit as st
import pandas as pd
import pickle
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://raw.githubusercontent.com/aliasif130408-eng/AI_powered_heart_disease_risk_assessment_app/main/heart_bg.png");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        background-color: #e6f0ff; /* fallback color if image doesn't load */
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.markdown(
    """
    <style>
    /* Target the Predict button specifically */
    button[kind="primary"] {
        background-color: #3399ff !important;  /* bright blue */
        color: white !important;               /* text color */
        font-size: 18px !important;
        border-radius: 10px !important;
        padding: 10px 20px !important;
    }
    button[kind="primary"]:hover {
        background-color: #0066cc !important;  /* darker blue on hover */
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>
    /* Background color */
    .stApp {
        background-color: #e6f0ff;  /* Light blue background */
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>
    /* Input fields background */
    div.stSlider, div.stNumberInput, div.stSelectbox {
        background-color: #cce0ff;  /* Light blue for the input container */
        border-radius: 8px;
        padding: 5px;
    }
    </style>
    """,
    unsafe_allow_html=True
)



st.markdown(
    """
    <style>
    /* Button color */
    div.stButton > button:first-child {
        background-color: #3399ff;  /* Bright blue */
        color: white;
    }
    div.stButton > button:hover {
        background-color: #0066cc;  /* Darker blue on hover */
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <style>
    /* Dropdown menu background and text color */
    div[role="listbox"] {
        background-color: #cce0ff;  /* Light blue dropdown */
        color: #003366;  /* Dark blue text */
    }
    </style>
    """,
    unsafe_allow_html=True
)


# Load the trained model

# --- Model & Preprocessor Loading (patched) ---
import os
import pickle
import numpy as np

app_dir = os.path.dirname(__file__) or "."

# Prefer best_model.pkl in App folder
best_model_path = os.path.join(app_dir, "best_model.pkl")
fallback_model_path = os.path.join(app_dir, "..", "model.pkl")
model = None
if os.path.exists(best_model_path):
    try:
        model = pickle.load(open(best_model_path, "rb"))
        # loaded
    except Exception as e:
        st.error(f"Failed to load best_model.pkl: {e}")
        model = None

if model is None and os.path.exists(fallback_model_path):
    try:
        model = pickle.load(open(fallback_model_path, "rb"))
    except Exception as e:
        st.error(f"Failed to load fallback model: {e}")
        model = None

if model is None:
    st.error("No usable model file found. Please ensure App/best_model.pkl or model.pkl exists.")
    st.stop()

# Try loading encoder (cbe_encoder.pkl). If loading fails (commonly due to missing category_encoders),
# show a helpful message and stop, since model expects encoded inputs.
encoder = None
enc_path = os.path.join(app_dir, "cbe_encoder.pkl")
if os.path.exists(enc_path):
    try:
        encoder = pickle.load(open(enc_path, "rb"))
    except Exception as e:
        st.error("Could not load App/cbe_encoder.pkl. This often happens when the Python package 'category_encoders' is not installed in the environment used to unpickle the encoder.\n\nPlease install the package (pip install category_encoders) or provide a pipeline that includes preprocessing.\n\nDetailed error: " + str(e))
        st.stop()
else:
    st.error("Preprocessor (App/cbe_encoder.pkl) not found. The model requires the same preprocessing used during training. Please add cbe_encoder.pkl or use a saved pipeline.")
    st.stop()

# --- PREDICTION (clean mode: show only final result) ---
if st.button("🔍 Predict Heart Disease Risk"):
    try:
        X = input_df.copy()

        # Apply encoder
        X_trans = encoder.transform(X)  # category_encoders usually returns a DataFrame

        # If model exposes feature_names_in_ (scikit-learn >=1.0), reindex to that order
        if hasattr(model, "feature_names_in_"):
            try:
                cols_required = list(model.feature_names_in_)
                # Ensure X_trans is a DataFrame
                import pandas as _pd
                if not isinstance(X_trans, _pd.DataFrame):
                    X_trans = _pd.DataFrame(X_trans)
                # Reindex columns, filling missing with 0
                X_trans = X_trans.reindex(columns=cols_required, fill_value=0)
            except Exception:
                # fallback: continue without reindexing
                pass

        # Convert to numpy if model expects array-like
        X_input = X_trans.values if hasattr(X_trans, "values") else X_trans

        # Use predict_proba if available to compute classification by threshold 0.5
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_input)
            # positive class probability assumed at index 1
            positive_prob = proba[0][1] if proba.shape[1] > 1 else proba[0][0]
            prediction = int(positive_prob >= 0.5)
        else:
            prediction = int(model.predict(X_input)[0])

        result = "🩺 **High Risk of Heart Disease**" if prediction == 1 else "💖 **Low Risk of Heart Disease**"
        st.subheader(result)

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
        # In clean mode we do not display internal transformed data.
st.markdown(
    """
    <div style="text-align:center; color:#003366; font-size:14px; margin-top:40px;">
    This tool is for educational purposes only and does not replace professional medical advice. Always consult a qualified doctor for health concerns.
    </div>
    """,
    unsafe_allow_html=True
)















