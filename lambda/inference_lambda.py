import json, base64, torch, os
from src.model import TinyAE
import numpy as np

MODEL_PATH = os.getenv("MODEL_PATH", "/opt/model/model.pt")
_model = TinyAE(); _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu")); _model.eval()

def handler(event, context):
    # event: {"features": [..]}
    x = event.get("features", [])
    import torch as T
    xT = T.tensor(x, dtype=T.float32).unsqueeze(0)
    recon = _model(xT)
    score = T.mean((recon - xT)**2).item()
    return {"statusCode": 200, "body": json.dumps({"score": score, "anomaly": score > 0.8})}
