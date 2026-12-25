from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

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
app.mount(
    "/reports",
    StaticFiles(directory=str(REPORT_DIR)),
    name="reports"
)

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
            "report_url": f"/reports/{key}.html"
        }
    )


@app.get("/download/{key}")
async def download_model(key: str):
    model_path = MODEL_DIR / f"{key}.pkl"

    if model_path.exists():
        return FileResponse(
            path=str(model_path),
            filename=f"{key}.pkl",
            media_type="application/octet-stream"
        )

    return JSONResponse(
        status_code=404,
        content={"message": "Model not found."}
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