# Library Imports
import streamlit as st
import pandas as pd
import joblib
import time
from pathlib import Path





# Page Configuration
st.set_page_config(
    page_title="AcademicRisk",
    page_icon="🎓",
    layout="wide"
)

MODEL_DIR = Path(__file__).resolve().parent / "models"





# Load Model and Reference Values
@st.cache_resource
def load_model():
    model = joblib.load(
        MODEL_DIR / "student_academic_risk_random_forest_pipeline.pkl"
    )

    reference_values = joblib.load(
        MODEL_DIR / "reference_values.pkl"
    )

    return model, reference_values


try:
    model, reference_values = load_model()

except Exception:
    st.error("Unable to load the model. Please check the model files.")
    st.stop()





# Feature Labels
FEATURE_LABELS = {
    "program": "Program",
    "year_level": "Year Level",
    "shs_strand": "SHS Strand",
    "shs_gwa": "SHS GWA",
    "attendance_rate": "Attendance Rate",
    "weekly_study_hours": "Weekly Study Hours",
    "works_part_time": "Works Part-Time",
    "commute_minutes": "Commute Minutes",
    "internet_access": "Internet Access",
    "monthly_family_income": "Monthly Family Income",
    "lms_logins_per_week": "LMS Logins per Week",
    "avg_quiz_score": "Average Quiz Score",
    "scholarship": "Scholarship"
}





# Individual Prediction Explanation
def explain_prediction(student_data):

    risk_index = list(model.classes_).index(1)
    probability = model.predict_proba(student_data)[0][risk_index]

    effects = []

    for feature in student_data.columns:

        modified_student = student_data.copy()
        modified_student[feature] = reference_values[feature]

        modified_probability = model.predict_proba(
            modified_student
        )[0][risk_index]

        contribution = probability - modified_probability

        effects.append({
            "Feature": FEATURE_LABELS[feature],
            "Risk Contribution": contribution,
            "Absolute Effect": abs(contribution)
        })

    return pd.DataFrame(effects).sort_values(
        "Absolute Effect", ascending=False
    ).head(5)





# Application Header and Navigation
st.title("🎓 AcademicRisk")
st.caption("Student Academic Risk Prediction System")
st.divider()

prediction_tab, about_tab = st.tabs([
    "Risk Prediction",
    "About the Model"
])





# Risk Prediction Page
with prediction_tab:

    st.subheader("Student Assessment")
    st.write("Enter student information to predict academic risk.")

    with st.form("student_form"):

        # Student Profile
        st.markdown("#### :orange[01] · Student Profile")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            program = st.selectbox(
                "Program", ["BSCS", "BSIS", "BSIT", "BSEMC"]
            )

        with col2:
            year_level = st.selectbox(
                "Year Level", [1, 2, 3, 4]
            )

        with col3:
            shs_strand = st.selectbox(
                "SHS Strand", ["STEM", "GAS", "ABM", "HUMSS", "TVL"]
            )

        with col4:
            scholarship = st.selectbox(
                "Scholarship", ["No", "Yes"]
            )

        st.divider()





        # Academic Performance
        st.markdown("#### :orange[02] · Academic Performance")

        col1, col2, col3 = st.columns(3)

        with col1:
            shs_gwa = st.number_input(
                "SHS GWA", 76.4, 99.0, 85.0, 0.1
            )

            attendance_rate = st.number_input(
                "Attendance Rate (%)", 40.0, 99.9, 85.0, 0.1
            )

        with col2:
            weekly_study_hours = st.number_input(
                "Weekly Study Hours", 0.4, 40.0, 10.0, 0.1
            )

            lms_logins_per_week = st.number_input(
                "LMS Logins per Week", 0, 31, 10
            )

        with col3:
            avg_quiz_score = st.number_input(
                "Average Quiz Score", 40.5, 100.0, 80.0, 0.1
            )

        st.divider()





        # Socioeconomic Background
        st.markdown("#### :orange[03] · Socioeconomic Background")

        col1, col2 = st.columns(2)

        with col1:
            works_part_time = st.selectbox(
                "Works Part-Time", ["No", "Yes"]
            )

            internet_access = st.selectbox(
                "Internet Access", ["Home WiFi", "Mobile Data"]
            )

        with col2:
            commute_minutes = st.number_input(
                "Commute Minutes", 5.0, 180.0, 30.0, 1.0
            )

            monthly_family_income = st.selectbox(
                "Monthly Family Income",
                ["Below 10k", "10k-20k", "20k-40k",
                 "40k-80k", "Above 80k"]
            )





        # Prediction Button
        submitted = st.form_submit_button(
            "Predict Academic Risk →",
            type="primary",
            width="stretch"
        )





    # Student Data Preparation
    if submitted:

        try:
            student_data = pd.DataFrame([{
                "program": program,
                "year_level": year_level,
                "shs_strand": shs_strand,
                "shs_gwa": shs_gwa,
                "attendance_rate": attendance_rate,
                "weekly_study_hours": weekly_study_hours,
                "works_part_time": int(works_part_time == "Yes"),
                "commute_minutes": commute_minutes,
                "internet_access": internet_access,
                "monthly_family_income": monthly_family_income,
                "lms_logins_per_week": lms_logins_per_week,
                "avg_quiz_score": avg_quiz_score,
                "scholarship": int(scholarship == "Yes")
            }])





            # Input Validation
            if student_data.isnull().any().any():
                st.error("Please complete all required fields.")

            else:





                # Loading Indicator and Model Prediction
                with st.spinner(
                    "Analyzing student information and predicting academic risk..."
                ):
                    time.sleep(1.5)

                    prediction = model.predict(student_data)[0]
                    probabilities = model.predict_proba(student_data)[0]
                    explanation = explain_prediction(student_data)

                classes = list(model.classes_)

                at_risk = probabilities[classes.index(1)]
                not_at_risk = probabilities[classes.index(0)]





                # Prediction Results
                with st.container(border=True):

                    st.subheader("Prediction Results")
                    st.caption("Random Forest Classification")

                    if prediction == 1:
                        st.warning("Predicted Classification: At Risk")

                    else:
                        st.success("Predicted Classification: Not at Risk")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "At-Risk Probability",
                        f"{at_risk:.2%}",
                        border=True
                    )

                    col2.metric(
                        "Not-at-Risk Probability",
                        f"{not_at_risk:.2%}",
                        border=True
                    )

                    st.progress(float(at_risk))

                    st.caption(
                        "Probabilities are model estimates based on synthetic data."
                    )





                # Prediction Explanation
                with st.expander("Prediction Explanation", expanded=True):

                    st.write(
                        "Top five features influencing this prediction "
                        "relative to typical training dataset values."
                    )

                    display_df = explanation.copy()

                    display_df["Effect on Risk"] = display_df[
                        "Risk Contribution"
                    ].apply(
                        lambda x: "Increases Risk" if x > 0
                        else "Decreases Risk" if x < 0
                        else "No Effect"
                    )

                    display_df["Probability Change"] = display_df[
                        "Risk Contribution"
                    ].apply(lambda x: f"{x * 100:+.2f} pp")





                    # Feature Contribution Table
                    st.dataframe(
                        display_df[[
                            "Feature",
                            "Effect on Risk",
                            "Probability Change"
                        ]],
                        hide_index=True,
                        width="stretch"
                    )





                    # Feature Contribution Chart
                    chart_data = explanation.set_index(
                        "Feature"
                    )[["Risk Contribution"]] * 100

                    chart_data.columns = ["Probability Change (pp)"]

                    st.bar_chart(
                        chart_data,
                        horizontal=True,
                        color="#F4C542"
                    )

                    st.caption(
                        "Positive values indicate higher predicted risk; "
                        "negative values indicate lower predicted risk."
                    )

                    st.caption(
                        "pp = percentage points. Effects are not causal "
                        "and should not be added together."
                    )





        # Prediction Error Handling
        except Exception:
            st.error(
                "Unable to complete the prediction. "
                "Please check the entered information and try again."
            )





# About the Model Page
with about_tab:

    st.subheader("About the Model")

    st.write(
        "AcademicRisk demonstrates the identification of students "
        "who may be academically at risk using academic and "
        "socioeconomic information."
    )





    # Dataset Overview
    st.markdown("#### Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Student Records", "2,500", border=True)
    col2.metric("Original Columns", "15", border=True)
    col3.metric("Predictor Features", "13", border=True)

    st.caption("S1 – Student Academic Risk | Synthetic Dataset")





    # Dataset and Model Development
    with st.expander("Dataset and Model Development"):

        st.markdown("""
        **Dataset:** S1 – Student Academic Risk

        **Dataset Source:** Instructor-provided dataset

        **Dataset Type:** Synthetic

        **Dataset Context:** Philippine/Western Visayas

        **Dataset File:** S1_student_academic_risk.csv

        **Class Distribution:** Approximately 70/30 (Imbalanced)

        **ML Task:** Binary Classification

        **Target Variable:** at_risk

        **Target Classes:** 0 – Not at Risk, 1 – At Risk

        **Algorithms:**
        - Logistic Regression (Baseline)
        - Decision Tree
        - Random Forest

        **Selected Model:** Random Forest

        **Data Splitting:** 70% Training, 15% Validation, 15% Testing

        **Cross-Validation:** 5-Fold Stratified Cross-Validation

        **Hyperparameter Tuning:** RandomizedSearchCV
        """)

        st.write(
            "Random Forest was selected because it achieved "
            "the highest at-risk recall on the validation dataset."
        )





    # Model Performance
    st.markdown("#### Model Performance")

    st.caption("Random Forest results on the held-out test dataset.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "76.53%", border=True)
    col2.metric("Precision", "61.61%", border=True)
    col3.metric("Recall", "60.53%", border=True)

    col1.metric("F1-Score", "61.06%", border=True)
    col2.metric("Macro F1-Score", "72.13%", border=True)
    col3.metric("ROC-AUC", "80.17%", border=True)

    st.caption(
        "Precision, recall, and F1-score refer to the at-risk class."
    )





    # Confusion Matrix
    with st.expander("Confusion Matrix"):

        confusion_matrix_df = pd.DataFrame(
            [[218, 43], [45, 69]],
            index=["Actual Not at Risk", "Actual At Risk"],
            columns=["Predicted Not at Risk", "Predicted At Risk"]
        )

        st.dataframe(
            confusion_matrix_df,
            width="stretch"
        )

        st.write(
            "The model correctly classified 287 out of 375 test records."
        )





    # Model Interpretability
    with st.expander("Model Interpretability"):

        st.write(
            "Individual predictions are explained by replacing each "
            "feature with its training dataset reference value and "
            "measuring the change in predicted risk."
        )

        st.write(
            "Numerical features use the training median, while "
            "categorical features use the training mode."
        )





    # Limitations and Ethical Considerations
    with st.expander("Limitations and Ethical Considerations"):

        st.markdown("""
        - The model was trained using synthetic student data.
        - Predictions may contain errors.
        - Socioeconomic characteristics may introduce bias.
        - Student names and IDs are not required.
        - Student inputs are not saved to a database.
        - Predictions must not be used for actual academic decisions.
        """)





# Footer
st.divider()
st.caption("CS 105 - DATA SCIENCE 5 (Practical Machine Learning)")