from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_module
from app.modeling import train_and_save_model

client = TestClient(main_module.app)
TRAINING_DATA = "data/loan_data.csv"


def _reset_model(path: Path | None) -> None:
    main_module.MODEL_PATH = path if path is not None else Path("missing.pkl")
    main_module.loaded_artifact = None


def test_predict_requires_model(tmp_path: Path) -> None:
    _reset_model(tmp_path / "missing.pkl")

    response = client.post("/predict", json={"loan_amnt": 20000})

    assert response.status_code == 400
    assert "Model is not loaded" in response.json()["detail"]


def test_predict_single_record(tmp_path: Path) -> None:
    model_path = tmp_path / "model.pkl"
    train_and_save_model(TRAINING_DATA, model_path)
    _reset_model(model_path)

    response = client.post(
        "/predict",
        json={
            "person_age": 30,
            "person_gender": "male",
            "person_education": "Bachelor",
            "person_income": 80000,
            "person_emp_exp": 6,
            "person_home_ownership": "MORTGAGE",
            "loan_amnt": 12000,
            "loan_intent": "HOMEIMPROVEMENT",
            "loan_int_rate": 10.5,
            "cb_person_cred_hist_length": 7,
            "credit_score": 680,
            "previous_loan_defaults_on_file": "No",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["loan_status"] in {"approved", "rejected"}
    assert "approval_probability" in data[0]


def test_predict_from_csv_returns_rows_and_auc(tmp_path: Path) -> None:
    model_path = tmp_path / "model.pkl"
    train_and_save_model(TRAINING_DATA, model_path)
    _reset_model(model_path)

    csv_bytes = (
        "person_age,person_gender,person_education,person_income,person_emp_exp,"
        "person_home_ownership,loan_amnt,loan_intent,loan_int_rate,"
        "loan_percent_income,cb_person_cred_hist_length,credit_score,"
        "previous_loan_defaults_on_file,loan_status\n"
        "22,female,Master,71948,0,RENT,35000,PERSONAL,16.02,0.49,3,561,No,1\n"
        "21,female,High School,12282,0,OWN,1000,EDUCATION,11.14,0.08,2,504,Yes,0\n"
    ).encode()

    response = client.post(
        "/predict-from-csv",
        files={"file": ("clients.csv", csv_bytes, "text/csv")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["roc_auc"] is not None
    assert len(data["rows"]) == 2
    assert "predicted_loan_status" in data["rows"][0]
