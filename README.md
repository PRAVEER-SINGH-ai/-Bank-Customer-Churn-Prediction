# -Bank-Customer-Churn-Prediction
Full-stack deep learning application predicting bank customer churn using TensorFlow/Keras, Pydantic data validation, FastAPI REST API, and an interactive Streamlit UI.



# 🏦 Bank Customer Churn Prediction

An end-to-end deep learning web application that predicts whether a bank customer is likely to churn or stay, powered by a **Keras Artificial Neural Network (ANN)**, a **FastAPI** REST backend, and an interactive **Streamlit** frontend.

---

## 🚀 Tech Stack

- **Deep Learning & Preprocessing:** TensorFlow / Keras, Scikit-Learn (`StandardScaler`), Pandas, Joblib
- **Backend API:** FastAPI, Uvicorn, Pydantic v2 (`@computed_field` for automatic one-hot encoding)
- **Frontend UI:** Streamlit, Requests

---

## 📁 Project Structure

```text
├── app.py                # FastAPI backend & /predict endpoint
├── frontend.py           # Streamlit web application UI
├── churn_model.keras     # Trained Keras ANN model weights & architecture
├── model.pkl             # Fitted StandardScaler for numerical feature scaling
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

---

## ⚙️ Local Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
   cd YOUR_REPO_NAME
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv myenv
   # On Windows:
   myenv\Scripts\activate
   # On macOS/Linux:
   source myenv/bin/activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Running the Application

Open **two terminals** (with your virtual environment activated in both):

1. **Start the FastAPI backend server:**
   ```bash
   uvicorn app:app --reload
   ```
   - API runs at: `http://127.0.0.1:8000`
   - Interactive Swagger API docs: `http://127.0.0.1:8000/docs`

2. **Start the Streamlit frontend:**
   ```bash
   streamlit run frontend.py
   ```
   - Web app opens automatically at: `http://localhost:8501`

---

## 🔌 API Endpoint Example

### `POST /predict`

**Sample Request Payload:**
```json
{
  "CreditScore": 650,
  "Geography": "France",
  "Gender": "Male",
  "Age": 38,
  "Tenure": 5,
  "Balance": 60000.0,
  "NumOfProducts": 2,
  "HasCrCard": 1,
  "IsActiveMember": 1,
  "EstimatedSalary": 50000.0
}
```

**Sample Response:**
```json
{
  "churn_probability": 0.1423,
  "will_exit": 0,
  "prediction_label": "Retain"
}
```
