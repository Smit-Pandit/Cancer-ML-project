# 🩺 Wisconsin Breast Cancer Prediction using Machine Learning

## 📌 Overview

This project uses Machine Learning techniques to predict whether a breast tumor is **Malignant (Cancerous)** or **Benign (Non-Cancerous)** using the Wisconsin Breast Cancer Dataset.

The objective of this project is to build an accurate and explainable classification model that can assist in the early detection of breast cancer.

---

## 🚀 Features

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Feature selection and importance analysis
* Training and evaluation of multiple machine learning models
* Hyperparameter tuning using GridSearchCV
* Performance comparison using multiple evaluation metrics
* Model serialization for deployment

---

## 📂 Dataset

**Dataset:** Wisconsin Breast Cancer Dataset

The dataset contains features computed from digitized images of breast mass cell nuclei.

### Target Classes

* **Malignant (M)** → Cancerous
* **Benign (B)** → Non-Cancerous

### Number of Features

* 30 numerical features
* 569 samples

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-Learn
* XGBoost
* Joblib

---

## 📊 Machine Learning Workflow

### 1. Data Collection

* Load the Wisconsin Breast Cancer Dataset.

### 2. Data Preprocessing

* Handle missing values (if any).
* Encode target labels.
* Split data into training and testing sets.

### 3. Exploratory Data Analysis

* Correlation analysis
* Distribution plots
* Feature importance analysis

### 4. Model Training

The following models were explored:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier
* XGBoost Classifier

### 5. Hyperparameter Tuning

* GridSearchCV

### 6. Model Evaluation

Metrics used:

* Accuracy Score
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Confusion Matrix

---

## 📈 Results

| Metric        | Score  |
| ------------- | ------ |
| Test Accuracy | ~97%   |
| ROC-AUC Score | ~99.7% |

The Random Forest and XGBoost models achieved excellent performance in classifying malignant and benign tumors.

---

## 📷 Example Prediction

```python
prediction = model.predict(sample)

if prediction == 1:
    print("Malignant")
else:
    print("Benign")
```

---

## 📁 Project Structure

```text
Breast-Cancer-Prediction/
│
├── data/
│   └── breast_cancer.csv
│
├── notebooks/
│   └── EDA.ipynb
│
├── models/
│   └── model.pkl
│
├── app.py
├── requirements.txt
├── README.md
└── train.py
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Breast-Cancer-Prediction.git
cd Breast-Cancer-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

---

## 🎯 Future Improvements

* Deploy the model using Streamlit or Flask.
* Add SHAP explainability.
* Build an interactive dashboard.
* Compare additional ensemble methods.
* Integrate the model with a medical decision support system.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome.

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Smit Pandit**

First-Year AI Engineering Student | Machine Learning Enthusiast | Building AI and Data Science Projects.
