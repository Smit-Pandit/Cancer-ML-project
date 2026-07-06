import streamlit as st
import numpy as np
import joblib

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="Breast Cancer Predictor",
    page_icon="🩺",
    layout="centered"
)

# -------------------- Load Model --------------------
model = joblib.load("./models/CancerModelXGBOOST.pkl")

# -------------------- Title --------------------
st.title("🩺 Breast Cancer Prediction System")
st.write(
    """
    Predict whether a breast tumor is **Malignant** or **Benign**
    using an Explainable Machine Learning model.
    """
)

st.markdown("---")

# -------------------- Input Fields --------------------
st.header("📋 Enter Tumor Features")

col1, col2 = st.columns(2)

with col1:
    perimeter1 = st.number_input(
        "Perimeter Mean",
        min_value=0.0,
        format="%.5f"
    )

    radius1 = st.number_input(
        "Radius Mean",
        min_value=0.0,
        format="%.5f"
    )

    area1 = st.number_input(
        "Area Mean",
        min_value=0.0,
        format="%.5f"
    )

    concavity1 = st.number_input(
        "Concavity Mean",
        min_value=0.0,
        format="%.5f"
    )

    concave_points1 = st.number_input(
        "Concave Points Mean",
        min_value=0.0,
        format="%.5f"
    )

with col2:
    area2 = st.number_input(
        "Area SE",
        min_value=0.0,
        format="%.5f"
    )

    radius3 = st.number_input(
        "Radius Worst",
        min_value=0.0,
        format="%.5f"
    )

    perimeter3 = st.number_input(
        "Perimeter Worst",
        min_value=0.0,
        format="%.5f"
    )

    area3 = st.number_input(
        "Area Worst",
        min_value=0.0,
        format="%.5f"
    )

    concave_points3 = st.number_input(
        "Concave Points Worst",
        min_value=0.0,
        format="%.5f"
    )

st.markdown("---")

# -------------------- Prediction --------------------
if st.button("🔍 Predict"):

    features = np.array([[
        perimeter1,
        radius1,
        area1,
        concavity1,
        concave_points1,
        area2,
        radius3,
        perimeter3,
        area3,
        concave_points3
    ]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    st.header("🧠 Prediction")
    if np.all(features == 0):
        st.warning(
            "Please enter realistic tumor measurements. "
            "All zeros do not represent a valid patient."
        )
        st.stop()
    if prediction == 1:
        st.error(
            "🔴 Malignant Tumor Detected (Cancerous)"
        )
    else:
        st.success(
            "🟢 Benign Tumor Detected (Non-Cancerous)"
        )

    st.subheader("Prediction Confidence")

    st.write(
        f"🟢 Benign Probability: **{probability[0]*100:.2f}%**"
    )

    st.write(
        f"🔴 Malignant Probability: **{probability[1]*100:.2f}%**"
    )

    st.progress(float(max(probability)))

    st.markdown("---")

    # -------------------- SHAP --------------------
    st.header("🔍 Model Explainability")

    st.write(
        """
        SHAP (SHapley Additive Explanations) was used to understand
        which features contributed most to the model's predictions.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            "images/shap1.png",
            caption="SHAP Feature Contribution Plot",
            use_container_width=True
        )

    with col2:
        st.image(
            "images/shap2.png",
            caption="SHAP Waterfall Plot",
            use_container_width=True
        )

    st.info(
        "Features such as concave_points3, perimeter3, area3 and "
        "concave_points1 were among the most influential in the model's decisions."
    )

# -------------------- Footer --------------------
st.markdown("---")
st.caption(
    "Built using XGBoost, Streamlit and SHAP | Wisconsin Breast Cancer Dataset"
)