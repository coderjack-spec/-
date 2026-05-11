
from __future__ import annotations
from fastapi import FastAPI, File, Form, Request, UploadFile, Body
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import cv2
import numpy as np
import pandas as pd
import joblib
import os
import urllib.parse
import time
import uuid
from datetime import datetime
from utils import (
    load_sand_model,
    load_cement_model,
    load_concrete_strength_model,
    load_concrete_recommend_model,
    predict_sand,
    predict_cement,
    predict_concrete_strength,
    recommend_concrete_ratio
)

app = FastAPI(title="砂石智能识别与检测系统")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

users = {
    "admin": {"password": "admin123", "role": "admin", "created_at": time.time(), "status": "active", "user_code": "00001", "display_name": "管理员00001", "avatar": ""}
}

active_sessions = {}

MODEL_DIR = "model"
CLASS_NAMES = ["10-16", "10-20", "20-30", "5-10", "其他", "机制砂", "石屑"]
CEMENT_LABELS = ["Slump", "Slump_flow", "Cohesion", "Aggregate_coating"]

model_sand = None
model_cement = None
concrete_model = None
concrete_scaler = None
recommend_model = None

def load_models():
    global model_sand, model_cement, concrete_model, concrete_scaler, recommend_model
    print("正在加载模型...")
    
    sand_model_path = os.path.join(MODEL_DIR, "trained_mobilenetv2.pth")
    if os.path.exists(sand_model_path):
        model_sand = load_sand_model(sand_model_path)
        print("✓ 砂石识别模型加载成功")
    
    cement_model_path = os.path.join(MODEL_DIR, "cement_model_gpu.pth")
    if os.path.exists(cement_model_path):
        model_cement = load_cement_model(cement_model_path)
        print("✓ 水泥指标预测模型加载成功")
    
    concrete_strength_path = os.path.join(MODEL_DIR, "混凝土强度预测模型_XGBoost.pkl")
    if os.path.exists(concrete_strength_path):
        concrete_model, concrete_scaler = load_concrete_strength_model(concrete_strength_path)
        print("✓ 混凝土强度预测模型加载成功")
    
    concrete_recommend_path = os.path.join(MODEL_DIR, "concrete_xgb_v1.json")
    if os.path.exists(concrete_recommend_path):
        recommend_model = load_concrete_recommend_model(concrete_recommend_path)
        print("✓ 混凝土配比推荐模型加载成功")
    
    print("模型加载完成！")

@app.on_event("startup")
async def startup_event():
    load_models()

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/login")
async def login(data: dict = Body(...)):
    username = data.get("username")
    password = data.get("password")
    
    if not username or not password:
        return {"ok": False, "error": "请填写账号和密码"}
    
    if username not in users:
        return {"ok": False, "error": "账号或密码错误"}
    
    if users[username]["password"] != password:
        return {"ok": False, "error": "账号或密码错误"}
    
    session_id = f"session_{int(time.time())}_{username}"
    active_sessions[session_id] = username
    
    return {"ok": True, "session_id": session_id, "username": username}

@app.post("/api/feature1/infer")
async def feature1_infer(file: UploadFile = File(...)):
    if model_sand is None:
        return {"ok": False, "error": "砂石识别模型未加载"}
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        result = predict_sand(model_sand, image)
        return {"ok": True, "result": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.post("/api/feature2/infer")
async def feature2_infer(file: UploadFile = File(...)):
    if model_cement is None:
        return {"ok": False, "error": "水泥指标预测模型未加载"}
    
    try:
        contents = await file.read()
        temp_path = f"temp_{uuid.uuid4()}.mp4"
        with open(temp_path, "wb") as f:
            f.write(contents)
        
        result = predict_cement(model_cement, temp_path)
        os.remove(temp_path)
        return {"ok": True, "result": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.post("/api/feature3/predict")
async def feature3_predict(data: dict = Body(...)):
    if concrete_model is None or concrete_scaler is None:
        return {"ok": False, "error": "混凝土强度预测模型未加载"}
    
    try:
        result = predict_concrete_strength(concrete_model, concrete_scaler, data)
        return {"ok": True, "result": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.post("/api/feature3/recommend")
async def feature3_recommend(data: dict = Body(...)):
    if recommend_model is None:
        return {"ok": False, "error": "混凝土配比推荐模型未加载"}
    
    try:
        result = recommend_concrete_ratio(recommend_model, data)
        return {"ok": True, "result": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.get("/health")
async def health_check():
    return {"status": "ok", "models": {
        "sand": model_sand is not None,
        "cement": model_cement is not None,
        "concrete_strength": concrete_model is not None,
        "concrete_recommend": recommend_model is not None
    }}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
