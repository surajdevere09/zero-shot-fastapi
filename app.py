from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

class InputText(BaseModel):
    text: str
    labels: list[str]

@app.post("/classify")
def classify_text(input: InputText):
    result = classifier(input.text, candidate_labels=input.labels)
    return result
