# Student Academic Risk Prediction System

AcademicRisk is a machine learning web application that predicts student academic risk using academic and socioeconomic information.

Developed as a final project for CS 105 – DATA SCIENCE 5 (Practical Machine Learning).



## Live Application

Access the deployed AcademicRisk web application:

[Launch AcademicRisk](https://student-academic-risk-prediction-cs-105.streamlit.app)

Deployed using Streamlit Community Cloud.



## Features

- Student information input form
- Input validation and error handling
- Academic risk prediction
- Prediction probabilities
- Loading indicator
- Individual prediction explanation
- Feature contribution table and chart
- About the Model page
- Model performance information



## Machine Learning Models

- Logistic Regression (Baseline)
- Decision Tree
- Random Forest (Selected Model)

Random Forest was selected because it achieved the highest at-risk recall on the validation dataset.



## Dataset

- Dataset: S1 – Student Academic Risk
- Source: Instructor-provided dataset
- Type: Synthetic
- Context: Philippine/Western Visayas
- Records: 2,500
- Original Columns: 15
- Predictor Features: 13
- Task: Binary Classification
- Target Variable: `at_risk`
- Target Classes: 0 – Not at Risk, 1 – At Risk



## Model Performance

The selected Random Forest model was evaluated on a held-out test dataset of 375 student records.

| Metric | Random Forest |
|---|---:|
| Accuracy | 76.53% |
| Precision | 61.61% |
| Recall | 60.53% |
| F1-Score | 61.06% |
| Macro F1-Score | 72.13% |
| ROC-AUC | 80.17% |

Precision, recall, and F1-score refer to the at-risk class.



## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Google Colab
- Visual Studio Code
- Git and GitHub



## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/janegregori/student-academic-risk-prediction.git
cd student-academic-risk-prediction
```

Install the required dependencies using Python 3.12, preferably in an activated virtual environment:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```



## Group Members

- Eljie Canete
- Karen Carbon
- Jeneleen Facto
- Jane Pauleen Gregori
- Louise Joi Hader



## Disclaimer

This application uses synthetic student data and is intended for educational purposes only. Predictions must not be used for actual academic decisions.