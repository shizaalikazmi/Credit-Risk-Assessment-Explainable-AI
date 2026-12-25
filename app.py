
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

# -----------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------
# 2. CUSTOM DESIGN
# -----------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
.hero {
    background: linear-gradient(120deg, #14213d, #26456b);
    padding: 28px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    margin-bottom: 8px;
}
.hero p {
    color: #e4edf8;
    font-size: 16px;
}
div.stButton > button {
    background-color: #24476b;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}
div.stButton > button:hover {
    background-color: #17324d;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# 3. LOAD SAVED MODEL
# -----------------------------------------

import os
import tempfile
import urllib.request

@st.cache_resource
def load_artifacts():

    model_url = (
        "https://github.com/shizaalikazmi/"
        "Credit-Risk-Assessment-Explainable-AI/"
        "releases/download/v1.0/"
        "credit_risk_final_model.pkl"
    )

    model_path = os.path.join(
        tempfile.gettempdir(),
        "credit_risk_final_model.pkl"
    )

    if not os.path.exists(model_path):
        with urllib.request.urlopen(model_url, timeout=180) as response:
            with open(model_path, "wb") as file:
                file.write(response.read())

    return joblib.load(model_path)
try:
    artifacts = load_artifacts()
    model = artifacts["model"]
    feature_names = artifacts["feature_names"]
    threshold = artifacts["threshold"]

except Exception as e:
    st.error(f"Unable to load saved model: {e}")
    st.stop()


# -----------------------------------------
# 4. LOAD SHAP EXPLAINER
# -----------------------------------------

@st.cache_resource
def load_explainer():
    rf = model.named_steps["classifier"]
    return shap.TreeExplainer(rf)

try:
    explainer = load_explainer()
except Exception as e:
    explainer = None
    shap_error = str(e)


# -----------------------------------------
# 5. SESSION STATE
# -----------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


# -----------------------------------------
# 6. SIDEBAR
# -----------------------------------------

st.sidebar.title("💳 Credit Risk AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Credit Risk Assessment",
        "Prediction History",
        "FAQs",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Academic prototype for credit default risk "
    "assessment using Machine Learning and Explainable AI."
)


# -----------------------------------------
# 7. DASHBOARD
# -----------------------------------------

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Credit Risk Assessment System</h1>
        <p>
        Intelligent credit default prediction powered by
        Machine Learning and Explainable AI.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Selected Model", "Tuned Random Forest")
    col2.metric("Input Features", "27")
    col3.metric("CV F1-Score", "54.58%")

    st.subheader("Welcome to Credit Risk AI")

    st.write("""
    This application evaluates customer credit information
    and estimates the probability of future payment default.

    The system also provides an explanation of the factors
    influencing its prediction using SHAP.
    """)

    st.info(
        "Navigate to Credit Risk Assessment to enter customer "
        "information and generate a prediction."
    )


# -----------------------------------------
# 8. CREDIT RISK ASSESSMENT
# -----------------------------------------

elif page == "Credit Risk Assessment":

    st.title("🔍 Credit Risk Assessment")

    st.write(
        "Enter the customer's financial and repayment information "
        "to estimate default risk."
    )

    with st.form("credit_form"):

        # CUSTOMER INFORMATION
        st.subheader("1. Customer Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            sex = st.selectbox(
                "Sex",
                [1, 2],
                format_func=lambda x:
                "Male" if x == 1 else "Female"
            )

        with c2:
            education = st.selectbox(
                "Education",
                [1, 2, 3, 4, 5],
                format_func=lambda x: {
                    1: "Graduate School",
                    2: "University",
                    3: "High School",
                    4: "Others",
                    5: "Unknown"
                }[x]
            )

        with c3:
            marriage = st.selectbox(
                "Marital Status",
                [0, 1, 2, 3],
                format_func=lambda x: {
                    0: "Unknown",
                    1: "Married",
                    2: "Single",
                    3: "Others"
                }[x]
            )

        c4, c5 = st.columns(2)

        with c4:
            age = st.number_input(
                "Age (years)",
                min_value=18,
                max_value=100,
                value=30
            )

        with c5:
            limit_bal = st.number_input(
                "Credit Limit",
                min_value=10000,
                max_value=1000000,
                value=140000,
                step=10000
            )

        st.divider()

        # REPAYMENT HISTORY
        st.subheader("2. Repayment History")

        st.caption(
            "Enter the repayment status for the six historical months."
        )

        pay_options = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

        pay_labels = {
            -2: "-2: No consumption",
            -1: "-1: Paid duly",
             0: "0: Revolving credit",
             1: "1: Delay by 1 month",
             2: "2: Delay by 2 months",
             3: "3: Delay by 3 months",
             4: "4: Delay by 4 months",
             5: "5: Delay by 5 months",
             6: "6: Delay by 6 months",
             7: "7: Delay by 7 months",
             8: "8: Delay by 8 or more months"
        }

        p1, p2, p3 = st.columns(3)

        with p1:
            pay_0 = st.selectbox(
                "Most Recent Month (PAY_0)",
                pay_options,
                format_func=lambda x: pay_labels[x]
            )

            pay_2 = st.selectbox(
                "Two Months Ago (PAY_2)",
                pay_options,
                format_func=lambda x: pay_labels[x]
            )

        with p2:
            pay_3 = st.selectbox(
                "Three Months Ago (PAY_3)",
                pay_options,
                format_func=lambda x: pay_labels[x]
            )

            pay_4 = st.selectbox(
                "Four Months Ago (PAY_4)",
                pay_options,
                format_func=lambda x: pay_labels[x]
            )

        with p3:
            pay_5 = st.selectbox(
                "Five Months Ago (PAY_5)",
                pay_options,
                format_func=lambda x: pay_labels[x]
            )

            pay_6 = st.selectbox(
                "Six Months Ago (PAY_6)",
                pay_options,
                format_func=lambda x: pay_labels[x]
            )

        st.divider()

        # BILLING INFORMATION
        st.subheader("3. Billing Information")

        st.caption(
            "Enter bill statement amounts for the six historical months."
        )

        bill_values = {}

        bill_cols = st.columns(3)

        for i in range(1, 7):
            with bill_cols[(i - 1) % 3]:
                bill_values[f"BILL_AMT{i}"] = st.number_input(
                    f"Billing Amount {i}",
                    min_value=-1000000,
                    max_value=2000000,
                    value=0,
                    step=1000,
                    key=f"bill_{i}"
                )

        st.divider()

        # PAYMENT INFORMATION
        st.subheader("4. Payment Information")

        st.caption(
            "Enter payment amounts for the six historical months."
        )

        payment_values = {}

        payment_cols = st.columns(3)

        for i in range(1, 7):
            with payment_cols[(i - 1) % 3]:
                payment_values[f"PAY_AMT{i}"] = st.number_input(
                    f"Payment Amount {i}",
                    min_value=0,
                    max_value=2000000,
                    value=0,
                    step=1000,
                    key=f"payment_{i}"
                )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Predict Credit Risk",
            use_container_width=True
        )


    # -----------------------------------------
    # 9. PREDICTION
    # -----------------------------------------

    if submitted:

        # Original 23 features
        input_data = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
            "PAY_0": pay_0,
            "PAY_2": pay_2,
            "PAY_3": pay_3,
            "PAY_4": pay_4,
            "PAY_5": pay_5,
            "PAY_6": pay_6,
            **bill_values,
            **payment_values
        }

        # Automatic feature engineering
        bills = [
            bill_values[f"BILL_AMT{i}"]
            for i in range(1, 7)
        ]

        delayed_statuses = [
            pay_0, pay_2, pay_3, pay_4, pay_5, pay_6
        ]

        input_data["CREDIT_UTILIZATION"] = (
            bill_values["BILL_AMT1"] / limit_bal
        )

        input_data["AVG_CREDIT_UTILIZATION"] = (
            np.mean(bills) / limit_bal
        )

        if bill_values["BILL_AMT1"] > 0:
            input_data["PAYMENT_TO_BILL_RATIO"] = (
                payment_values["PAY_AMT1"] /
                bill_values["BILL_AMT1"]
            )
        else:
            input_data["PAYMENT_TO_BILL_RATIO"] = np.nan

        input_data["DELAYED_PAYMENT_COUNT"] = sum(
            value > 0 for value in delayed_statuses
        )

        # Exact training feature order
        input_df = pd.DataFrame(
            [input_data]
        ).reindex(columns=feature_names)

        try:
            probability = float(
                model.predict_proba(input_df)[0, 1]
            )

            prediction = int(probability >= threshold)

            st.divider()
            st.subheader("5. Prediction Results")

            r1, r2 = st.columns(2)

            with r1:
                st.metric(
                    "Default Probability",
                    f"{probability * 100:.2f}%"
                )

            with r2:
                st.metric(
                    "Decision Threshold",
                    f"{threshold:.2f}"
                )

            st.progress(probability)

            if prediction == 1:

                st.error(
                    "⚠️ Predicted Class: DEFAULT"
                )

                st.write(
                    "The model estimates that this customer "
                    "has a higher likelihood of payment default."
                )

            else:

                st.success(
                    "✅ Predicted Class: NON-DEFAULT"
                )

                st.write(
                    "The model estimates that this customer "
                    "is less likely to default."
                )

            st.caption(
                "This is a model prediction, not a guaranteed outcome."
            )

            # -----------------------------------------
            # 10. SHAP EXPLANATION
            # -----------------------------------------

            st.divider()
            st.subheader("6. Explainable AI - SHAP")

            if explainer is not None:

                try:
                    imputer = model.named_steps["imputer"]

                    transformed_input = imputer.transform(input_df)

                    shap_values = explainer.shap_values(
                        transformed_input
                    )

                    if isinstance(shap_values, list):
                        values = np.asarray(shap_values[1])[0]

                    else:
                        values = np.asarray(shap_values)

                        if values.ndim == 3:
                            values = values[0, :, 1]

                        elif values.ndim == 2:
                            values = values[0]

                    shap_df = pd.DataFrame({
                        "Feature": feature_names,
                        "SHAP Value": values
                    })

                    shap_df["Impact"] = np.where(
                        shap_df["SHAP Value"] > 0,
                        "Increases default prediction",
                        "Decreases default prediction"
                    )

                    shap_df["Absolute Impact"] = (
                        shap_df["SHAP Value"].abs()
                    )

                    shap_df = shap_df.sort_values(
                        "Absolute Impact",
                        ascending=False
                    ).head(8)

                    st.write(
                        "The following features had the largest "
                        "SHAP contributions for this prediction."
                    )

                    st.dataframe(
                        shap_df[
                            ["Feature", "SHAP Value", "Impact"]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        "Positive SHAP values push the model output "
                        "towards default; negative values push it "
                        "towards non-default. These are model "
                        "associations, not causal explanations."
                    )

                except Exception as e:
                    st.warning(
                        f"SHAP explanation could not be generated: {e}"
                    )

            else:
                st.warning(
                    f"SHAP explainer unavailable: {shap_error}"
                )

            # -----------------------------------------
            # 11. SAVE HISTORY
            # -----------------------------------------

            st.session_state.history.append({
                "Probability": round(probability * 100, 2),
                "Prediction": (
                    "Default" if prediction == 1
                    else "Non-Default"
                )
            })

        except Exception as e:
            st.error(f"Prediction error: {e}")


# -----------------------------------------
# 12. PREDICTION HISTORY
# -----------------------------------------

elif page == "Prediction History":

    st.title("📋 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        history_df.index = range(1, len(history_df) + 1)

        st.dataframe(
            history_df,
            use_container_width=True
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info(
            "No predictions have been generated in this session yet."
        )


# -----------------------------------------
# 13. FAQs
# -----------------------------------------

elif page == "FAQs":

    st.title("❓ Frequently Asked Questions")

    with st.expander("What is credit risk assessment?"):
        st.write(
            "It is the process of estimating the likelihood "
            "that a borrower may fail to repay credit."
        )

    with st.expander("Which machine learning model is used?"):
        st.write(
            "The application uses a Tuned Random Forest classifier."
        )

    with st.expander("What does default probability mean?"):
        st.write(
            "It is the model's estimated probability of payment default."
        )

    with st.expander("What is SHAP?"):
        st.write(
            "SHAP explains how individual input features contribute "
            "to a model prediction. It does not establish causation."
        )

    with st.expander("Does a non-default prediction guarantee repayment?"):
        st.write(
            "No. Machine learning predictions are estimates and "
            "cannot guarantee future financial behavior."
        )


# -----------------------------------------
# 14. ABOUT PROJECT
# -----------------------------------------

elif page == "About Project":

    st.title("📘 About This Project")

    st.write("""
    **Project:** Credit Risk Assessment + Explainable AI

    **Subject:** Introduction to Data Sciences

    **Dataset:** Default of Credit Card Clients (Taiwan)

    **Selected Model:** Tuned Random Forest

    **Interface:** Streamlit

    **Explainability:** SHAP

    **Libraries:** Python, Pandas, NumPy, Scikit-learn,
    XGBoost, SHAP, Joblib and Streamlit.
    """)

    st.warning("""
    Academic prototype only. This model was trained on historical
    Taiwanese credit-card data and has not been validated for
    Pakistani borrowers or real lending decisions. Predictions
    should not be used as the sole basis for financial decisions.
    """)


# -----------------------------------------
# 15. FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "Credit Risk Assessment + Explainable AI | "
    "Academic Machine Learning Project"
)
