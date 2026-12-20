# 🚀 ChurnIQ – Customer Churn Prediction System

### An End-to-End Machine Learning & Cloud Computing Project

<p align="center">
  <b>Predict Customer Churn. Understand Customer Behaviour. Improve Retention.</b>
</p>

<p align="center">
  <a href="https://shivanshcustomerchunkprediction.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Containerization-Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
</p>

---

## 🌐 Live Application

**Try ChurnIQ here:**

🔗 https://shivanshcustomerchunkprediction.streamlit.app/

ChurnIQ is an interactive machine learning application that analyses customer information, predicts potential customer churn and provides insights through an analytics dashboard.

---

## 📌 Project Overview

Customer churn refers to the situation where customers stop using a company's products or services.

Retaining existing customers is important for businesses because acquiring new customers can be expensive.

**ChurnIQ – Customer Intelligence** is an end-to-end machine learning project developed to identify customers who may be at risk of leaving a business.

The system uses customer demographic information, membership details, transaction behaviour, login activity and feedback to generate churn predictions.

It combines data science, machine learning, interactive visualization, containerization and cloud deployment into one application.

## 🎯 Project Objectives

- Analyse customer behaviour and identify churn patterns.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Apply feature engineering techniques.
- Train and compare multiple machine learning algorithms.
- Predict customer churn using trained models.
- Visualize customer insights through an interactive dashboard.
- Containerize the application using Docker.
- Deploy the application using Streamlit Community Cloud.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Hugging Face | Dataset acquisition |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| Matplotlib & Seaborn | Exploratory data visualization |
| Scikit-learn | Machine learning and preprocessing |
| Logistic Regression | Classification algorithm |
| Random Forest | Ensemble learning algorithm |
| XGBoost | Gradient boosting algorithm |
| Joblib | Model serialization and loading |
| Streamlit | Frontend and web application |
| Plotly | Interactive analytics and charts |
| Docker | Application containerization |
| Git & GitHub | Version control and source code management |
| Streamlit Community Cloud | Cloud deployment |

---

## 📊 Dataset Information

The project uses a customer churn dataset obtained through Hugging Face.

### Dataset Details

| Attribute | Details |
|---|---|
| Dataset source | Hugging Face |
| Total records | 36,992 |
| Cleaned dataset columns | 24 |
| Feature-engineered columns | 33 |
| Target variable | `churn_risk_score` |
| Problem type | Binary Classification |

### Important Features

Some of the customer attributes used in the project include:

- Age
- Gender
- Region Category
- Membership Category
- Joining Date
- Joined Through Referral
- Preferred Offer Types
- Medium of Operation
- Internet Option
- Days Since Last Login
- Average Time Spent
- Average Transaction Value
- Customer Feedback
- Points in Wallet

**Target Variable:**

`churn_risk_score`

- `1` – Churn class
- `0` – Retained class

---

## 🔄 Project Workflow

The project follows a complete machine learning pipeline.

```text
             Hugging Face Dataset
                      |
                      ▼
               Data Collection
                      |
                      ▼
                 Data Cleaning
                      |
                      ▼
          Exploratory Data Analysis
                      |
                      ▼
              Feature Engineering
                      |
                      ▼
             Data Preprocessing
                      |
                      ▼
              Train / Test Split
                      |
                      ▼
             Model Development
                      |
          ┌───────────┼───────────┐
          ▼           ▼           ▼
       Logistic    Random      XGBoost
      Regression   Forest
          └───────────┼───────────┘
                      |
                      ▼
              Model Evaluation
                      |
                      ▼
             Save Trained Model
                  (Joblib)
                      |
                      ▼
             Streamlit Application
                      |
                      ▼
             Docker Containerization
                      |
                      ▼
          Streamlit Community Cloud
                      |
                      ▼
                Live Web App
```

---

## 🤖 Machine Learning Algorithms

Three classification algorithms were implemented and compared.

### 1. Logistic Regression

- Used as a baseline classification algorithm.
- Estimates the probability of customer churn.
- Suitable for binary classification problems.

### 2. Random Forest

- Uses multiple decision trees.
- Combines predictions from different trees.
- Can capture nonlinear relationships in customer data.

### 3. XGBoost

- Uses gradient boosting.
- Builds decision trees sequentially.
- Corrects errors from previous trees.
- Designed for efficient learning on structured datasets.

### Initial Model Performance

The following are recorded initial model evaluation results:

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 86.90% |
| Random Forest | 93.01% |
| XGBoost | 93.55% |

### Recorded Initial XGBoost Metrics

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 93.55% |
| Precision | 93.53% |
| Recall | 94.63% |
| F1-Score | 94.08% |
| ROC-AUC | 97.47% |

**Important:** These are initial evaluation results, not a claim of leakage-free final performance. During model validation, unusually strong relationships between membership category and the target were identified. Further leakage-safe validation and retraining are required before treating these scores as production performance.

---

## 📈 Application Features

ChurnIQ provides three major application modules.

### 1. Dashboard Overview

- Total customer statistics.
- Churned customer count.
- Retained customer count.
- Overall churn percentage.
- Interactive charts and visualizations.

### 2. Predict Customer Churn

- Enter customer information.
- Process customer attributes through the trained model pipeline.
- Generate a churn prediction.
- Display estimated churn probability.
- Identify potentially high-risk customers.

### 3. Customer Analytics

- Customer churn analysis.
- Membership category analysis.
- Region-wise customer insights.
- Age-based customer analysis.
- Customer feedback analysis.
- Interactive Plotly visualizations.

---

## ☁️ Cloud Deployment

The application is deployed using **Streamlit Community Cloud**.

### Why Streamlit Community Cloud?

- Easy deployment through GitHub integration.
- No need to manually configure a cloud server.
- Provides a publicly accessible application URL.
- Supports Streamlit applications directly.
- Simplifies application updates and demonstrations.

### Deployment Workflow

1. Develop the application using Streamlit.
2. Prepare the Python dependencies in `requirements.txt`.
3. Push the project source code to GitHub.
4. Connect the GitHub repository to Streamlit Community Cloud.
5. Select `app.py` as the application entry point.
6. Deploy the application.
7. Test the live application.

**Live URL:** https://shivanshcustomerchunkprediction.streamlit.app/

---

## 🐳 Docker Containerization

Docker is used as the containerization technology for packaging the application and its dependencies.

It helps maintain a consistent execution environment and improves portability.

### Docker Commands

Build the Docker image:

```bash
docker build -t churniq .
```

Run the container:

```bash
docker run -p 8501:8501 churniq
```

Open the application:

```text
http://localhost:8501
```

*Note: These commands assume the repository contains a Dockerfile configured to expose Streamlit on port 8501.*

Docker is a separate deployment option; the current public application is hosted on Streamlit Community Cloud.

---

## 💻 Local Installation and Setup

Follow these steps to run ChurnIQ locally.

### Prerequisites

- Python 3.13 or compatible project environment.
- Git.
- pip.
- Required project files and trained model artifact.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project

```bash
cd customer-churn-prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, generally at:

```text
http://localhost:8501
```

**Note:** Ensure the required processed datasets and trained model files are present at the paths expected by `app.py`.

---

## 📁 Project Structure

The project is organized into data processing, machine learning, model artifacts and application components.

```text
customer-churn-prediction/
│
├── app.py
│
├── train_model.py
│
├── requirements.txt
│
├── Dockerfile
│
├── data/
│   ├── raw/
│   │
│   └── processed/
│       ├── customer_churn_feature_engineered.csv
│       └── customer_churn_negative_treated.csv
│
├── models/
│   └── trained_model.joblib
│
├── notebooks/
│
├── README.md
│
└── .gitignore
```

*The structure above is a representative layout. Update the model directory and filenames to match the actual files in your repository.*

---

## 📏 Model Evaluation Metrics

The models are evaluated using the following metrics:

| Metric | Meaning |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | Correct positive predictions among all predicted positives |
| Recall | Correct positive predictions among all actual positives |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between the two classes |

### Validation and Reliability

Model validation is important to ensure that the system learns meaningful customer patterns instead of relying on misleading information.

The project includes a target-leakage audit to identify features that may contain information about the target variable.

Important validation considerations:

- Separate training, validation and test data.
- Fit preprocessing only on training data.
- Avoid target-derived or post-outcome features.
- Compare candidate algorithms using validation metrics.
- Evaluate the selected model on held-out test data.
- Monitor performance when new customer data becomes available.

---

## 🔮 Future Improvements

Possible improvements include:

- Leakage-safe model retraining and validation.
- Hyperparameter optimization.
- SHAP-based model explainability.
- Customer retention recommendation engine.
- Real-time customer data integration.
- Database integration.
- User authentication and access control.
- Model monitoring and performance tracking.
- Deployment on Google Cloud Run or AWS.
- Automated CI/CD pipeline.

---

## 🎓 Academic Project Information

**Project Title:** Customer Churn Prediction System (ChurnIQ)

**Student Name:** Shivansh Acharya

**Enrollment Number:** 0108AI241060

**Scholar Number:** CSAI35060

**Branch:** Artificial Intelligence and Data Science (AIADS)

**Year:** Third Year

**College:** Samrat Ashok Technological Institute, Vidisha

**Subject:** Cloud Computing Lab

**Faculty:** Vaibhav Sir

---

## 👨‍💻 Developed By

**Shivansh Acharya**

Artificial Intelligence and Data Science

Samrat Ashok Technological Institute, Vidisha

### Connect

- GitHub: Add your GitHub profile URL here.
- Live Application: https://shivanshcustomerchunkprediction.streamlit.app/

---

## ⭐ Acknowledgements

Special thanks to the faculty of Samrat Ashok Technological Institute, Vidisha, for their guidance and support.

Thanks to the open-source communities behind Python, Scikit-learn, XGBoost, Streamlit, Docker and Hugging Face for providing the tools and technologies used in this project.

---

<p align="center">
  <b>Built with ❤️ using Python, Machine Learning and Cloud Computing.</b>
</p>
