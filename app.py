from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn
import numpy as np
import joblib

encoder = joblib.load("encoder.pkl")
scaler = joblib.load("scaler.pkl")
model = joblib.load("xgboost.pkl")

app = FastAPI()

class borrowers(BaseModel):
    annual_income: float = Field(..., example=29367.99)
    debt_to_income_ratio: float = Field(..., example=0.084) 
    credit_score: int = Field(..., example=736)
    loan_amount: float = Field(..., example=2528.42) 
    interest_rate: float = Field(..., example=13.67) 
    gender: str = Field(..., example="Female")
    marital_status: str = Field(..., example="Single")
    education_level: str = Field(..., example="High School")
    employment_status: str = Field(..., example="Other") 
    loan_purpose: str = Field(..., example="Other")
    grade_subgrade: str = Field(..., example="C3")

def encode_grade_subgrade(grade):
    grades = ['A1','A2','A3','A4','A5','B1','B2','B3','B4','B5','C1','C2','C3','C4','C5','D1',
     'D2','D3','D4','D5','E1','E2','E3','E4','E5','F1','F2','F3','F4','F5']
    grade_dic = {x: y for x, y in zip(grades, range(1, 31))}
    if grade in grade_dic.keys():
        return grade_dic[grade]
    else:
        return -1


@app.get("/")
def get():
    return({"Message": "Welcome to our app"})

@app.post("/predict")
def predict(payload: borrowers):

    num_features = [[payload.annual_income, payload.debt_to_income_ratio, payload.credit_score, payload.loan_amount,
    payload.interest_rate]]

    cat_features = [[payload.gender, payload.marital_status, payload.education_level,
                    payload.employment_status, payload.loan_purpose]]
    
    encode_grade = encode_grade_subgrade(payload.grade_subgrade)

    
    cat_features = encoder.transform(cat_features)
    num_features = scaler.transform(num_features)
    total_features = np.hstack([num_features[0], cat_features[0], [encode_grade]]).reshape(1, -1)

    preds = model.predict(total_features)
    if int(preds[0]) == 1:
        prediction = "Customer Likely to pay back"
    else:
        prediction = "Customer not likely to pay back"

    return {f"Prediction: {prediction}"}

if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8080
    uvicorn.run(app, host=host, port=port)

    

    


