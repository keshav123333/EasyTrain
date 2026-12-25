from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from starlette.background import BackgroundTask
from fastapi.middleware.cors import CORSMiddleware
 

from Select_model.select_model import models, param_grids
from model.model_select import select_model
from model.preprocessing import model_train

from ydata_profiling import ProfileReport

import pandas as pd
import uuid
import joblib
import os
import json
from pathlib import Path


app = FastAPI()

# Storage configuration
BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(BASE_DIR)))

MODEL_DIR = STORAGE_DIR / "trained_models"
REPORT_DIR = STORAGE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Serve generated reports
 

# CORS configuration
origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def delete_file(file_path: Path):
    try:
        file_path.unlink(missing_ok=True)
    except OSError as error:
        print(f"Cleanup failed for {file_path}: {error}")


def get_safe_key(key: str):
    try:
        return str(uuid.UUID(key))
    except ValueError:
        return None


@app.get("/reports/{key}.html")
async def preview_report(key: str):
    safe_key = get_safe_key(key)

    if not safe_key:
        return JSONResponse(status_code=404, content={"message": "Report not found."})

    report_path = REPORT_DIR / f"{safe_key}.html"

    if not report_path.exists():
        return JSONResponse(status_code=404, content={"message": "Report not found."})

    return FileResponse(
        path=str(report_path),
        media_type="text/html"
    )


@app.get("/download-report/{key}")
async def download_report(key: str):
    safe_key = get_safe_key(key)

    if not safe_key:
        return JSONResponse(status_code=404, content={"message": "Report not found."})

    report_path = REPORT_DIR / f"{safe_key}.html"

    if not report_path.exists():
        return JSONResponse(status_code=404, content={"message": "Report not found."})

    return FileResponse(
        path=str(report_path),
        filename=f"{safe_key}.html",
        media_type="text/html",
        background=BackgroundTask(delete_file, report_path)
    )


@app.post("/upload")
async def upload(target: str = Form(...), file: UploadFile = File(...)):
    df = pd.read_csv(file.file)
    available_models = select_model(df, target)

    return JSONResponse(
        status_code=200,
        content={"models": available_models}
    )


@app.post("/model")
async def get_model(
    model_name: str = Form(...),
    model_type: str = Form(...),
    file: UploadFile = File(...),
    target: str = Form(...),
    parameters: str = Form(...)
):
    parameters = json.loads(parameters)

    model_type = model_type.strip().lower()
    model_name = model_name.strip().lower()

    model_class = models[model_type][model_name]
    model = model_class()

    df = pd.read_csv(file.file)

    response = model_train(df, target, model, model_type)

    trained_model = response["model"]
    other_info = dict(list(response.items())[1:])

    key = str(uuid.uuid4())

    # Save trained model
    model_path = MODEL_DIR / f"{key}.pkl"
    joblib.dump(trained_model, model_path)

    # Generate and save profiling report
    profile_path = REPORT_DIR / f"{key}.html"
    profile = ProfileReport(
        df,
        title="Data Profiling Report",
        explorative=True
    )
    profile.to_file(str(profile_path))

    return JSONResponse(
        status_code=200,
        content={
            "model_key": f"/download/{key}",
            "other_info": other_info,
            "report_url": f"/reports/{key}.html",
            "report_download_url": f"/download-report/{key}"
        }
    )


@app.get("/download/{key}")
async def download_model(key: str):
    safe_key = get_safe_key(key)

    if not safe_key:
        return JSONResponse(status_code=404, content={"message": "Model not found."})

    model_path = MODEL_DIR / f"{safe_key}.pkl"

    if not model_path.exists():
        return JSONResponse(status_code=404, content={"message": "Model not found."})

    return FileResponse(
        path=str(model_path),
        filename=f"{safe_key}.pkl",
        media_type="application/octet-stream",
        background=BackgroundTask(delete_file, model_path)
    )


@app.get("/model/parameters/{model_name}/{model_type}")
async def get_model_parameters(model_name: str, model_type: str):
    model_name = model_name.strip().lower()
    model_type = model_type.strip().lower()

    if model_type in param_grids and model_name in param_grids[model_type]:
        return JSONResponse(
            status_code=200,
            content={"parameters": param_grids[model_type][model_name]}
        )

    return JSONResponse(
        status_code=404,
        content={"message": "Model parameters not found."}
    )