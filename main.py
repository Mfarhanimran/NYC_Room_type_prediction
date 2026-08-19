from fastapi import FastAPI
import joblib
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from pydantic import BaseModel,Field
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()

app.add_middleware(CORSMiddleware,
allow_origins=["*"], 
allow_methods=["*"], 
allow_headers=["*"]
)
Columns = ['neighbourhood_group','neighbourhood','latitude','longitude','price',
           'minimum_nights','number_of_reviews','reviews_per_month','calculated_host_listings_count',
           'availability_365']

model = joblib.load("best_rf_model_pipeline.pkl")

class Features(BaseModel):
    neighbourhood_group: str
    neighbourhood: str
    latitude: float = Field(ge=-90,le=90)
    longitude: float = Field(ge=-180,le=180)
    price: float = Field(ge=0)
    minimum_nights: int = Field(ge=0)
    number_of_reviews: int = Field(ge=0)
    reviews_per_month: float = Field(ge=0)
    calculated_host_listings_count: int = Field(ge=0)
    availability_365: int = Field(ge=0,le=365)

@app.get("/")
def homepage():
    return "The Api of your model is working"

@app.post("/predict")
def prediction(features:Features):
    user_input_df = pd.DataFrame([features.dict()],columns=Columns)
    prediction = model.predict(user_input_df)
    probability = model.predict_proba(user_input_df)

    return {
        "prediction " : prediction[0],
        "probability" : probability.tolist()
    }