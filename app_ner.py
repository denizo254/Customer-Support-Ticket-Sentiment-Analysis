from fastapi import FastAPI
from pydantic import BaseModel
import spacy

# Load trained spaCy model
nlp = spacy.load("ner_bootstrap_model/model-best")

app = FastAPI(title="NER Ticket Classifier API")

# Request schema
class TicketInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "NER Ticket Classifier API is running 🚀"}

@app.post("/extract")
def extract_entities(ticket: TicketInput):
    doc = nlp(ticket.text)
    ents = [
        {"text": ent.text, "label": ent.label_}
        for ent in doc.ents
    ]
    return {"text": ticket.text, "entities": ents}
