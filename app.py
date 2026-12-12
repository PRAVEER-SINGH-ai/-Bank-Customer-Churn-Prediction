from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel,Field,computed_field
from typing import Literal,Annotated
import joblib
import tensorflow as tf
import pandas as pd 


# ==========================================
# 1. LOAD SAVED MODEL & PREPROCESSOR
# ==========================================
# Load the trained Keras deep learning model (the neural network brain)
model = tf.keras.models.load_model("churn_model.keras")

# Load the saved StandardScaler (renamed to model.pkl) to scale incoming numbers
scaler = joblib.load("model.pkl")

app=FastAPI(title="PRAVEER's  DL MODEL API")

# pydantic model to validate incoming data


class UserInput(BaseModel):
    CreditScore: Annotated[
        int,
        Field(ge=300, le=850, description="Customer's credit score (300 to 850)", examples=[650])
    ]
    Geography: Annotated[
        Literal["France", "Germany", "Spain"],
        Field(description="Country where the customer resides", examples=["France"])
    ]
    Gender: Annotated[
        Literal["Male", "Female"],
        Field(description="Customer's gender", examples=["Male"])
    ]
    Age: Annotated[
        int,
        Field(ge=18, le=120, description="Customer's age in years", examples=[38])
    ]
    Tenure: Annotated[
        int,
        Field(ge=0, le=50, description="Number of years the customer has been with the bank", examples=[5])
    ]
    Balance: Annotated[
        float,
        Field(ge=0.0, description="Account balance in euros", examples=[60000.0])
    ]
    NumOfProducts: Annotated[
        int,
        Field(ge=1, le=4, description="Number of bank products the customer uses (1 to 4)", examples=[2])
    ]
    HasCrCard: Annotated[
        Literal[0, 1],
        Field(description="Whether the customer has a credit card (1 = Yes, 0 = No)", examples=[1])
    ]
    IsActiveMember: Annotated[
        Literal[0, 1],
        Field(description="Whether the customer is an active member (1 = Yes, 0 = No)", examples=[1])
    ]
    EstimatedSalary: Annotated[
        float,
        Field(ge=0.0, description="Estimated annual salary of the customer", examples=[50000.0])
    ]

    # Computed fields automatically derived from Geography & Gender
    @computed_field
    @property
    def Geography_Germany(self) -> int:
        return 1 if self.Geography == "Germany" else 0

    @computed_field
    @property
    def Geography_Spain(self) -> int:
        return 1 if self.Geography == "Spain" else 0

    @computed_field
    @property
    def Gender_Male(self) -> int:
        return 1 if self.Gender == "Male" else 0

@app.post('/predict')
def predict_churn(data:UserInput):

    # Step A: Build a 1-row DataFrame in the EXACT column order used during training
    df = pd.DataFrame([{
        "CreditScore": data.CreditScore,
        "Age": data.Age,
        "Tenure": data.Tenure,
        "Balance": data.Balance,
        "NumOfProducts": data.NumOfProducts,
        "HasCrCard": data.HasCrCard,
        "IsActiveMember": data.IsActiveMember,
        "EstimatedSalary": data.EstimatedSalary,
        "Geography_Germany": data.Geography_Germany,
        "Geography_Spain": data.Geography_Spain,
        "Gender_Male": data.Gender_Male
    }])

    # 1. Scale the DataFrame (outputs a NumPy array) Shrink big numbers down to small numbers using the saved scaler
    features_scaled = scaler.transform(df)

    # 2. Run the Keras model & extract the single probability float,Predict churn probability (0.0 to 1.0) and convert NumPy float to Python float
    probability = float(model.predict(features_scaled)[0][0])

    # 3. Convert probability to 0 or 1 and return JSON
    will_exit = 1 if probability > 0.5 else 0

    return JSONResponse(
        status_code=200,
        content={
            "churn_probability": round(probability, 4),
            "will_exit": will_exit,
            "prediction_label": "Churn" if will_exit == 1 else "Retain"
        }
    )


