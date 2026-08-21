from transformers import RobertaForSequenceClassification
from src.config import MODEL_NAME
import torch

def get_model():
    model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    return model
