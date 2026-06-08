from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.modeling import (
    DEFAULT_MODEL_PATH,
    load_artifact,
    predict_csv,
    predict_dataframe,
    save_artifact,
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
STATIC_DIR = PROJECT_DIR / "static"
MODEL_PATH = DEFAULT_MODEL_PATH

app = FastAPI(title="Mortgage Approval Service", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

loaded_artifact: dict[str, Any] | None = None


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    artifact = _get_artifact(required=False)
    return {
        "status": "ok",
        "model_loaded": artifact is not None,
        "model_path": str(MODEL_PATH),
    }


@app.post("/upload-model")
async def upload_model(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.endswith(".pkl"):
        raise HTTPException(status_code=422, detail="Upload a .pkl file")

    try:
        content = await file.read()
        tmp_path = MODEL_PATH.with_suffix(".uploaded.pkl")
        tmp_path.write_bytes(content)
        artifact = load_artifact(tmp_path)
        save_artifact(artifact, MODEL_PATH)
        tmp_path.unlink(missing_ok=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Model loading error: {exc}") from exc

    global loaded_artifact
    loaded_artifact = artifact
    return {
        "status": "success",
        "best_model": artifact.get("best_model"),
        "metrics": artifact.get("metrics", {}),
    }


@app.post("/predict")
async def predict(payload: Any = Body(...)) -> list[dict[str, Any]]:
    artifact = _get_artifact(required=True)
    records = _payload_to_records(payload)

    try:
        import pandas as pd

        result, _ = predict_dataframe(pd.DataFrame(records), artifact)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return result.replace({float("nan"): None}).to_dict(orient="records")


@app.post("/predict-from-csv")
async def predict_from_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    artifact = _get_artifact(required=True)
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=422, detail="Upload a .csv file")

    try:
        content = await file.read()
        return predict_csv(content, artifact)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _get_artifact(required: bool) -> dict[str, Any] | None:
    global loaded_artifact

    if loaded_artifact is None and MODEL_PATH.exists():
        try:
            loaded_artifact = load_artifact(MODEL_PATH)
        except Exception as exc:
            if required:
                raise HTTPException(status_code=400, detail=f"Saved model is broken: {exc}") from exc

    if required and loaded_artifact is None:
        raise HTTPException(status_code=400, detail="Model is not loaded. Use /upload-model first.")

    return loaded_artifact


def _payload_to_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and "records" in payload:
        records = payload["records"]
    elif isinstance(payload, dict):
        records = [payload]
    else:
        raise HTTPException(status_code=422, detail="Body must be an object or a list of objects")

    if not records:
        raise HTTPException(status_code=422, detail="No records provided")
    if not all(isinstance(record, dict) for record in records):
        raise HTTPException(status_code=422, detail="Each record must be an object")
    return records

