# Real-Time Anomaly Detection – PyTorch & AWS Lambda

**Stack:** Python, PyTorch, Kafka, AWS Lambda, DynamoDB, Airflow, ELK/CloudWatch

Low-latency anomaly detection on streaming events with automated retraining and full observability.

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --out artifacts/model.pt
python streaming/kafka_producer.py --topic events
python streaming/kafka_consumer.py --topic events --model artifacts/model.pt
```

## Airflow retraining
- Use `airflow/dags/anomaly_retrain.py` to schedule retraining and model promotion.

## Lambda
- `lambda/inference_lambda.py` shows a minimal handler you can deploy with your model to achieve <150ms cold-starts (with proper packaging).

