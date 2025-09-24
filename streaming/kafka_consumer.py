import argparse, json, torch, numpy as np, time
from kafka import KafkaConsumer
from src.model import TinyAE

def score(model, x):
    x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
    recon = model(x)
    mse = torch.mean((recon - x)**2).item()
    return mse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="events")
    ap.add_argument("--bootstrap_servers", default="localhost:9092")
    ap.add_argument("--model", default="artifacts/model.pt")
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()

    model = TinyAE(); model.load_state_dict(torch.load(args.model)); model.eval()
    cons = KafkaConsumer(args.topic, bootstrap_servers=args.bootstrap_servers, value_deserializer=lambda m: json.loads(m.decode()))
    for msg in cons:
        x = msg.value["features"]
        s = score(model, x)
        alert = s > args.threshold
        print({"timestamp": msg.value["ts"], "score": round(s,4), "anomaly": alert})
