import argparse, time, json, numpy as np
from kafka import KafkaProducer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="events")
    ap.add_argument("--bootstrap_servers", default="localhost:9092")
    args = ap.parse_args()
    prod = KafkaProducer(bootstrap_servers=args.bootstrap_servers, value_serializer=lambda v: json.dumps(v).encode())
    rng = np.random.default_rng(7)
    while True:
        event = {"ts": time.time(), "features": rng.normal(0,1,16).tolist()}
        prod.send(args.topic, event)
        time.sleep(0.1)
