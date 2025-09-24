from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG("anomaly_retrain", start_date=datetime(2025,1,1), schedule_interval="@daily", catchup=False) as dag:
    train = BashOperator(
        task_id="train",
        bash_command="python /usr/local/airflow/dags/../src/train.py --out /usr/local/airflow/dags/../artifacts/model.pt",
    )
