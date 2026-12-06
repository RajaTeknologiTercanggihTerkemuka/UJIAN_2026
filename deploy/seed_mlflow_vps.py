"""
Verify MLflow Tracking Server connectivity and ensure V2.1 run is preserved without duplicates.
For V2.1, Experiment 'InceptionResNetV1_Partial_FineTuning_V2' and Run ID
'a4262f4d009b49ac94f7f64f16fbd7c1' already live on the MLflow server.
This script NEVER overwrites or duplicates V2.1 experiments/runs.
"""
from __future__ import annotations
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000").rstrip("/")
V2_EXP_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "InceptionResNetV1_Partial_FineTuning_V2").strip()
V2_RUN_ID = os.getenv("MLFLOW_RUN_ID", "a4262f4d009b49ac94f7f64f16fbd7c1").strip()


def api(method: str, path: str, payload: dict | None = None) -> dict:
    url = f"{TRACKING_URI}/api/2.0/mlflow/{path.lstrip('/')}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_mlflow() -> bool:
    for _ in range(15):
        try:
            with urllib.request.urlopen(f"{TRACKING_URI}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def main() -> int:
    if not wait_mlflow():
        print(f"[MLFLOW SYNC] MLflow belum siap di {TRACKING_URI}, lewati pengecekan.")
        return 0

    # 1. Check whether target V2.1 run already exists on server
    if V2_RUN_ID:
        try:
            run_resp = api("GET", f"runs/get?run_id={urllib.parse.quote(V2_RUN_ID)}")
            run_info = run_resp.get("run", {}).get("info", {})
            print(
                f"[MLFLOW SYNC] Run V2.1 ditemukan (run_id={run_info.get('run_id')}, "
                f"status={run_info.get('status')}). Tidak membuat duplikat."
            )
            return 0
        except urllib.error.HTTPError:
            pass

    # 2. Check whether target V2.1 experiment already exists on server
    if V2_EXP_NAME:
        try:
            exp_resp = api(
                "GET",
                f"experiments/get-by-name?experiment_name={urllib.parse.quote(V2_EXP_NAME)}",
            )
            exp = exp_resp.get("experiment", {})
            print(
                f"[MLFLOW SYNC] Experiment '{exp.get('name')}' (id={exp.get('experiment_id')}) "
                f"sudah tersedia di MLflow. Tidak membuat duplikat."
            )
            return 0
        except urllib.error.HTTPError:
            pass

    print(
        f"[MLFLOW SYNC] Server MLflow aktif di {TRACKING_URI}. "
        f"Experiment '{V2_EXP_NAME}' / Run '{V2_RUN_ID}' tidak diduplikasi secara otomatis."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
