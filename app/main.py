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

# ======================================
# 1. 创建FastAPI应用
# ======================================
app = FastAPI(title="砂石智能识别与检测系统")

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有方法
    allow_headers=["*"],  # 允许所有头部
)

# 添加全局异常处理器，确保所有错误都返回 JSON
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    import traceback
    error_detail = traceback.format_exc()
    print(f"[全局异常捕获] {type(exc).__name__}: {str(exc)}")
    print(f"[全局异常堆栈]\n{error_detail}")
    return JSONResponse(
        status_code=500,
        content={
            "ok": False,
            "error": str(exc),
            "detail": error_detail[:500] if error_detail else "未知错误"
        }
    )

# ======================================
# 2. 静态文件
# ======================================
app.mount("/static", StaticFiles(directory="static"), name="static")

# ======================================
# 3. 模板配置
# ======================================
templates = Jinja2Templates(directory="templates")

# ======================================
# 4. 认证配置
# ======================================

# 模拟用户数据存储
users = {
    "admin": {"password": "admin123", "role": "admin", "created_at": time.time(), "status": "active", "user_code": "00001", "display_name": "管理员00001", "avatar": "", "usage_records": [], "download_records": [], "production_batches": [], "is_super_admin": True}
}

# 超级管理员列表（不能删除、不能取消管理资格）
SUPER_ADMINS = ["admin"]

# 用户注册顺序计数器
user_registration_order = 1

# 模拟会话存储
active_sessions = {}

# 权限配置
PERMISSIONS = {
    "admin": ["view_users", "manage_users", "view_logs", "manage_files", "view_stats"],
    "user": ["use_features", "download_results"]
}

# 日志文件
LOG_FILE = "user_activity.log"

# 用户数据文件
USER_DATA_FILE = "users_data.json"
MODEL_CONFIG_FILE = "model_config.json"
SESSION_DATA_FILE = "sessions_data.json"
SUGGESTIONS_FILE = "suggestions.json"
MAILBOX_FILE = "mailbox.json"
# AI API配置文件
AI_API_CONFIG_FILE = "ai_api_config.json"
# 模型管理配置文件
MODEL_MANAGEMENT_FILE = "model_management.json"

# 模型配置
MODELS_CONFIG = {
    "feature1": [
        {"name": "砂石识别模型_MobileNetV2_3.5M", "path": "模型存放/trained_mobilenetv2.pth"},
        {"name": "砂石识别模型_ShuffleNetV2_2.3M", "path": "模型存放/shufflenetv2_best.pth"}
    ],
    "feature2": [
        {"name": "水泥指标预测模型_ResNet18_11.7M", "path": "模型存放/cement_model_gpu.pth", "use_normalize": True},
        {"name": "水泥指标预测模型_ResNet34_21.3M", "path": "模型存放/final.pth", "use_normalize": False},
        {"name": "水泥指标预测模型_EfficientNet-B0_5.3M", "path": "模型存放/efficientnet_best.pth", "use_normalize": False}
    ],
    "feature3_strength": [{"name": "混凝土强度预测模型_XGBoost", "path": "模型存放/混凝土强度预测模型_XGBoost.pkl"}],
    "feature3_recommend": [{"name": "混凝土配比推荐模型_XGBoost", "path": "模型存放/concrete_xgb_v1.json"}]
}

# 模型路径规范化：如果文件不存在，尝试加 "模型存放/" 前缀
def normalize_model_path(path):
    if not path:
        return path
    if os.path.exists(path):
        return path
    prefixed = os.path.join("模型存放", os.path.basename(path))
    if os.path.exists(prefixed):
        return prefixed
    return path

# 加载混凝土强度预测模型（XGBoost pkl）
def load_concrete_strength_model(model_path):
    try:
        norm_path = normalize_model_path(model_path)
        if not os.path.exists(norm_path):
            print(f"[WARNING] 强度模型文件不存在: {model_path}")
            return None, None
        model = joblib.load(norm_path)
        # 优先在同目录找标准化器
        scaler_path = os.path.join(os.path.dirname(norm_path) or "模型存放", "标准化器.pkl")
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
        else:
            scaler = concrete_scaler  # 使用全局默认标准化器
        print(f"  [OK] 强度模型加载成功: {norm_path}")
        return model, scaler
    except Exception as e:
        print(f"[WARNING] 强度模型加载失败 {model_path}: {e}")
        return None, None

# 加载混凝土配比推荐模型（XGBoost json）
def load_concrete_recommend_model(model_path):
    try:
        from xgboost import Booster
        norm_path = normalize_model_path(model_path)
        if not os.path.exists(norm_path):
            print(f"[WARNING] 推荐模型文件不存在: {model_path}")
            return None
        model = Booster()
        model.load_model(norm_path)
        print(f"  [OK] 推荐模型加载成功: {norm_path}")
        return model
    except Exception as e:
        print(f"[WARNING] 推荐模型加载失败 {model_path}: {e}")
        return None

# 用户选择的模型
SELECTED_MODELS = {}

# 全局模型变量
model_sand = None
model_cement = None
concrete_model = None
concrete_scaler = None
recommend_model = None

# 保存用户数据到文件
def save_users_data():
    import json
    try:
        with open(USER_DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(users, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存用户数据失败: {e}")

# 加载用户数据从文件
def load_users_data():
    import json
    global user_registration_order
    try:
        if os.path.exists(USER_DATA_FILE):
            with open(USER_DATA_FILE, "r", encoding="utf-8") as f:
                loaded_users = json.load(f)
                users.update(loaded_users)
                # 计算最大的用户编码号
                for user_data in users.values():
                    if "user_code" in user_data:
                        try:
                            code_num = int(user_data["user_code"])
                            if code_num >= user_registration_order:
                                user_registration_order = code_num + 1
                        except:
                            pass
                print(f"已加载 {len(loaded_users)} 个用户数据")
    except Exception as e:
        print(f"加载用户数据失败: {e}")

# 保存模型配置
def save_model_config():
    import json
    try:
        config = {
            "SELECTED_MODELS": SELECTED_MODELS
        }
        with open(MODEL_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存模型配置失败: {e}")

# 加载模型配置
def load_model_config():
    import json
    global SELECTED_MODELS
    try:
        if os.path.exists(MODEL_CONFIG_FILE):
            with open(MODEL_CONFIG_FILE, "r", encoding="utf-8") as f:
                config = json.load(f)
                if "SELECTED_MODELS" in config:
                    SELECTED_MODELS = config["SELECTED_MODELS"]
                    print("已加载模型配置")
    except Exception as e:
        print(f"加载模型配置失败: {e}")

# AI API默认配置
DEFAULT_AI_API_CONFIG = {
    "provider": "openai",
    "api_key": "",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-3.5-turbo",
    "temperature": 0.7,
    "max_tokens": 2000
}

# 保存AI API默认配置
def save_ai_api_config(config):
    import json
    try:
        with open(AI_API_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存AI API配置失败: {e}")

# 加载AI API默认配置
def load_ai_api_config():
    import json
    try:
        if os.path.exists(AI_API_CONFIG_FILE):
            with open(AI_API_CONFIG_FILE, "r", encoding="utf-8") as f:
                config = json.load(f)
                # 确保每个配置都有id和name字段
                configs = config.get("configs", [])
                for cfg in configs:
                    if "id" not in cfg:
                        cfg["id"] = f"config_{int(time.time())}"
                    if "name" not in cfg:
                        cfg["name"] = f"配置 {len(configs)}"
                # 如果没有默认配置，使用第一个配置作为默认配置
                if "default" not in config and configs:
                    config["default"] = configs[0]
                # 如果既没有默认配置也没有配置列表，返回空配置
                if not config.get("default") and not configs:
                    return {
                        "default": None,
                        "configs": []
                    }
                return config
    except Exception as e:
        print(f"加载AI API配置失败: {e}")
    # 返回空配置
    return {
        "default": None,
        "configs": []
    }

# 模型管理数据结构
# {
#   "default_models": {
#     "feature1": [{id, name, path, is_default}],
#     "feature2": [...],
#     "feature3": [...]
#   },
#   "user_models": {
#     "username": {
#       "feature1": [...],
#       ...
#     }
#   }
# }
def init_model_management():
    import json
    if not os.path.exists(MODEL_MANAGEMENT_FILE):
        initial_data = {
            "default_models": {
                "feature1": [],
                "feature2": [],
                "feature3_strength": [],
                "feature3_recommend": []
            },
            "user_models": {}
        }
        try:
            with open(MODEL_MANAGEMENT_FILE, "w", encoding="utf-8") as f:
                json.dump(initial_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"初始化模型管理失败: {e}")

# 加载模型管理数据
def load_model_management():
    import json
    try:
        if os.path.exists(MODEL_MANAGEMENT_FILE):
            with open(MODEL_MANAGEMENT_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"加载模型管理失败: {e}")
    return {
        "default_models": {
            "feature1": [],
            "feature2": [],
            "feature3_strength": [],
            "feature3_recommend": []
        },
        "user_models": {}
    }

# 保存模型管理数据
def save_model_management(data):
    import json
    try:
        with open(MODEL_MANAGEMENT_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存模型管理失败: {e}")

# 保存会话数据到文件
def save_sessions_data():
    import json
    try:
        with open(SESSION_DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(active_sessions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存会话数据失败: {e}")

# 加载会话数据从文件
def load_sessions_data():
    import json
    try:
        if os.path.exists(SESSION_DATA_FILE):
            with open(SESSION_DATA_FILE, "r", encoding="utf-8") as f:
                loaded_sessions = json.load(f)
                active_sessions.update(loaded_sessions)
                print(f"已恢复 {len(loaded_sessions)} 个会话")
    except Exception as e:
        print(f"加载会话数据失败: {e}")

# 记录日志
def log_activity(username, action, details=None, record_type=None):
    import json
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    user_code = users.get(username, {}).get("user_code", "")
    log_entry = {
        "timestamp": timestamp,
        "username": username,
        "user_code": user_code,
        "action": action,
        "details": details
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    
    # 同时记录到用户的个人使用记录中
    if username in users and record_type:
        usage_record = {
            "timestamp": timestamp,
            "action": action,
            "type": record_type,
            "details": details
        }
        if "usage_records" not in users[username]:
            users[username]["usage_records"] = []
        users[username]["usage_records"].insert(0, usage_record)
        # 只保留最近100条记录
        if len(users[username]["usage_records"]) > 100:
            users[username]["usage_records"] = users[username]["usage_records"][:100]

# 记录下载日志
def log_download(username, filename, size=None, record_type=None):
    import json
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    user_code = users.get(username, {}).get("user_code", "")
    log_entry = {
        "timestamp": timestamp,
        "username": username,
        "user_code": user_code,
        "action": "download",
        "details": {"filename": filename, "size": size}
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    
    if username in users:
        download_record = {
            "timestamp": timestamp,
            "filename": filename,
            "size": size,
            "type": record_type
        }
        if "download_records" not in users[username]:
            users[username]["download_records"] = []
        users[username]["download_records"].insert(0, download_record)
        if len(users[username]["download_records"]) > 100:
            users[username]["download_records"] = users[username]["download_records"][:100]
        save_users_data()

# ======================================
# 4. 模型配置
# ======================================
CLASS_NAMES = ['10-16', '10-20', '20-30', '5-10', '其他', '机制砂', '石屑']
CEMENT_LABELS = ["Slump", "Slump_flow", "Cohesion", "Aggregate_coating"]
FRAME_SKIP = 10

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 专门给水泥模型用的transform，没有Normalize！
cement_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])




# 砂石模型
def load_sand_model(model_path=None, arch=None):
    if model_path is None:
        model_path = SELECTED_MODELS.get("feature1", "模型存放/trained_mobilenetv2.pth")
    
    try:
        print(f"\n{'='*80}")
        print(f"加载砂石模型: {os.path.basename(model_path)}")
        print(f"{'='*80}")
        
        state_dict = None
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location="cpu")
            print(f"  ✅ 原始state_dict: {len(state_dict)}个key")
        
        # 先清理前缀，再根据权重结构判断架构
        cleaned_dict = {}
        if state_dict:
            for k, v in state_dict.items():
                if k.startswith("model."):
                    new_key = k.replace("model.", "")
                elif k.startswith("backbone."):
                    new_key = k.replace("backbone.", "")
                else:
                    new_key = k
                cleaned_dict[new_key] = v
            print(f"  ✅ 清理前缀后: {len(cleaned_dict)}个key")
        
        # 优先使用明确指定的架构，否则通过权重结构判断（完全不依赖文件名）
        if arch:
            use_shufflenet = (arch == "shufflenetv2")
            detected_by = f"显式指定 arch={arch}"
        elif cleaned_dict:
            # ShuffleNetV2 的 state_dict 包含 stage2./stage3./stage4. 前缀的层
            use_shufflenet = any(
                k.startswith("stage2.") or k.startswith("stage3.") or k.startswith("stage4.")
                for k in cleaned_dict
            )
            detected_by = "state_dict结构自动识别"
        else:
            use_shufflenet = False
            detected_by = "无法读取权重，默认MobileNetV2"
        
        def _make_shufflenet():
            m = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
            m.fc = nn.Linear(m.fc.in_features, len(CLASS_NAMES))
            return m

        def _make_mobilenet():
            m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            for idx, param in enumerate(m.parameters()):
                param.requires_grad = (idx >= 40)
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASS_NAMES))
            return m

        # 按自动检测的顺序排好要尝试的架构
        if use_shufflenet:
            candidates = [("ShuffleNetV2", _make_shufflenet), ("MobileNetV2", _make_mobilenet)]
        else:
            candidates = [("MobileNetV2", _make_mobilenet), ("ShuffleNetV2", _make_shufflenet)]

        print(f"  📌 架构判断: {'ShuffleNetV2' if use_shufflenet else 'MobileNetV2'}（{detected_by}）")

        loaded_model = None
        if cleaned_dict:
            # 依次用 strict=True 尝试每种架构
            for arch_name, make_fn in candidates:
                try:
                    m = make_fn()
                    m.load_state_dict(cleaned_dict, strict=True)
                    m.eval()
                    print(f"  ✅ {arch_name} strict=True 加载成功")
                    loaded_model = m
                    break
                except Exception:
                    print(f"  ⚠️ {arch_name} strict=True 失败，尝试下一个...")

            if loaded_model is None:
                # 所有已知架构 strict=True 均失败，用第一候选 strict=False 强制加载
                arch_name, make_fn = candidates[0]
                try:
                    m = make_fn()
                    missing, unexpected = m.load_state_dict(cleaned_dict, strict=False)
                    m.eval()
                    print(f"  ⚠️ {arch_name} strict=False 加载（missing={len(missing)}, unexpected={len(unexpected)}）")
                    loaded_model = m
                except Exception as e2:
                    print(f"  ❌ strict=False 也失败: {e2}")
        else:
            # 没有权重文件，返回未初始化的第一候选
            arch_name, make_fn = candidates[0]
            loaded_model = make_fn()
            loaded_model.eval()
            print(f"  ⚠️ 无权重文件，使用预训练 {arch_name}")

        return loaded_model
    except Exception as e:
        print(f"[WARNING] Sand/stone model loading failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


# ===================== 水泥模型加载 =====================
def load_cement_model(model_path=None, arch=None):
    if model_path is None:
        model_path = SELECTED_MODELS.get("feature2", "模型存放/cement_model_gpu.pth")
    
    class CementModelWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.model.eval()
        
        def forward(self, x):
            with torch.no_grad():
                output = self.model(x)
                if output.dim() == 1:
                    output = output.unsqueeze(0)
                return output
    
    try:
        if os.path.exists(model_path):
            print(f"\n{'='*80}")
            print(f"加载模型: {os.path.basename(model_path)}")
            print(f"{'='*80}")
            
            state_dict = torch.load(model_path, map_location="cpu")
            print(f"  ✅ 原始 state_dict: {len(state_dict)} 个键")
            
            # 打印前几个键看看
            print(f"\n  原始 state_dict 前10个键:")
            for i, k in enumerate(list(state_dict.keys())[:10]):
                print(f"    [{i}] {k}: {state_dict[k].shape}")
            
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith("model."):
                    new_key = k.replace("model.", "")
                elif k.startswith("resnet."):
                    new_key = k.replace("resnet.", "")
                else:
                    new_key = k
                new_state_dict[new_key] = v
            print(f"\n  清理前缀后: {len(new_state_dict)} 个键")
            
            # 分析结构
            fc_weight_keys = [k for k in new_state_dict.keys() if ('fc' in k.lower() or 'classifier' in k.lower()) and 'weight' in k.lower()]
            fc_all_keys = [k for k in new_state_dict.keys() if ('fc' in k.lower() or 'classifier' in k.lower())]
            num_fc_layers = len(fc_weight_keys)
            print(f"\n  分析模型结构:")
            print(f"    FC相关键: {len(fc_all_keys)} 个")
            for k in sorted(fc_all_keys):
                print(f"      {k}: {new_state_dict[k].shape}")
            print(f"    FC层数量(按weight计算): {num_fc_layers}")
            
            # 通过 state_dict 结构自动识别架构
            has_layer_blocks = {}
            for k in new_state_dict.keys():
                if k.startswith("layer"):
                    layer_name = k.split(".")[0]
                    block_num = int(k.split(".")[1])
                    if layer_name not in has_layer_blocks:
                        has_layer_blocks[layer_name] = set()
                    has_layer_blocks[layer_name].add(block_num)

            is_resnet34 = (
                len(has_layer_blocks.get("layer1", set())) >= 3 or
                len(has_layer_blocks.get("layer2", set())) >= 4
            )
            is_efficientnet = "conv_stem.weight" in new_state_dict

            print(f"  📌 自动识别: {'EfficientNet-B0' if is_efficientnet else ('ResNet34' if is_resnet34 else 'ResNet18')}")

            import timm as _timm

            # 每种架构生成多个 head 变体供尝试
            def _make_efficientnet_variants():
                variants = []
                for head in [
                    lambda in_d: nn.Sequential(nn.Linear(in_d, 128), nn.ReLU(), nn.Linear(128, 4)),
                    lambda in_d: nn.Linear(in_d, 4),
                ]:
                    m = _timm.create_model('efficientnet_b0', pretrained=False)
                    m.classifier = head(m.classifier.in_features)
                    variants.append(("EfficientNet-B0", m))
                return variants

            def _make_resnet34_variants():
                variants = []
                for head in [
                    lambda fc_in: nn.Sequential(nn.Linear(fc_in, 256), nn.ReLU(), nn.Linear(256, 4)),
                    lambda fc_in: nn.Linear(fc_in, 4),
                ]:
                    m = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
                    m.fc = head(m.fc.in_features)
                    variants.append(("ResNet34", m))
                return variants

            def _make_resnet18_variants():
                variants = []
                for head in [
                    lambda fc_in: nn.Sequential(nn.Linear(fc_in, 256), nn.ReLU(), nn.Linear(256, 4)),
                    lambda fc_in: nn.Linear(fc_in, 4),
                ]:
                    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
                    m.fc = head(m.fc.in_features)
                    variants.append(("ResNet18", m))
                return variants

            # 根据显式 arch 或自动识别决定候选顺序
            if arch == "efficientnet" or (not arch and is_efficientnet):
                ordered_variants = (
                    _make_efficientnet_variants() +
                    _make_resnet18_variants() +
                    _make_resnet34_variants()
                )
            elif arch == "resnet34" or (not arch and is_resnet34):
                ordered_variants = (
                    _make_resnet34_variants() +
                    _make_resnet18_variants() +
                    _make_efficientnet_variants()
                )
            else:
                ordered_variants = (
                    _make_resnet18_variants() +
                    _make_resnet34_variants() +
                    _make_efficientnet_variants()
                )

            loaded_model = None
            # 第一轮：strict=True 依次尝试所有变体
            for arch_name, m in ordered_variants:
                try:
                    m.load_state_dict(new_state_dict, strict=True)
                    m.eval()
                    print(f"  ✅ {arch_name} strict=True 加载成功")
                    loaded_model = m
                    break
                except Exception:
                    pass

            if loaded_model is None:
                # 第二轮：strict=False 用第一候选强制加载
                arch_name, m = ordered_variants[0]
                try:
                    missing, unexpected = m.load_state_dict(new_state_dict, strict=False)
                    m.eval()
                    print(f"  ⚠️ {arch_name} strict=False 加载（missing={len(missing)}, unexpected={len(unexpected)}）")
                    loaded_model = m
                except Exception as e2:
                    print(f"  ❌ strict=False 也失败: {e2}")

            if loaded_model is None:
                return None

            return CementModelWrapper(loaded_model)
        else:
            print(f"[WARNING] 模型文件不存在: {model_path}")
            return None
    except Exception as e:
        print(f"[WARNING] Cement model loading failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


# 全局模型变量（存储所有模型）
all_models = {
    "feature1": {},
    "feature2": {},
    "feature3_strength": {},    # {path: (model, scaler)}
    "feature3_recommend": {}    # {path: model}
}
model_sand = None
model_cement = None


# 初始化模型管理器（启动时不加载任何模型）
def initialize_models_manager():
    print("[INFO] 初始化模型管理器...")
    # 只清空全局变量，不加载任何模型
    global model_sand, model_cement, concrete_model, concrete_scaler, recommend_model
    model_sand = None
    model_cement = None
    concrete_model = None
    concrete_scaler = None
    recommend_model = None
    print("[INFO] 模型管理器初始化完成（空壳模式，等待添加模型）")


def get_model_arch(path, feature):
    data = load_model_management()
    for m in data.get("default_models", {}).get(feature, []):
        if m.get("path") == path:
            return m.get("arch", "")
    return ""


# 动态加载单个模型（添加模型或选择模型时调用）
def load_single_model(feature, path, arch=""):
    """动态加载单个模型到 all_models 缓存中"""
    try:
        norm_path = normalize_model_path(path)
        if not os.path.exists(norm_path):
            return False, "模型文件不存在"
        
        if feature == "feature1":
            if path not in all_models.get("feature1", {}):
                loaded = load_sand_model(norm_path, arch=arch)
                if loaded:
                    all_models.setdefault("feature1", {})[path] = loaded
                    return True, ""
                else:
                    return False, "模型加载失败"
            return True, ""
        
        elif feature == "feature2":
            if path not in all_models.get("feature2", {}):
                loaded = load_cement_model(norm_path, arch=arch)
                if loaded:
                    all_models.setdefault("feature2", {})[path] = loaded
                    return True, ""
                else:
                    return False, "模型加载失败"
            return True, ""
        
        elif feature == "feature3_strength":
            if path not in all_models.get("feature3_strength", {}):
                loaded, scaler = load_concrete_strength_model(norm_path)
                if loaded:
                    all_models.setdefault("feature3_strength", {})[path] = (loaded, scaler)
                    return True, ""
                else:
                    return False, "模型加载失败"
            return True, ""
        
        elif feature == "feature3_recommend":
            if path not in all_models.get("feature3_recommend", {}):
                loaded = load_concrete_recommend_model(norm_path)
                if loaded:
                    all_models.setdefault("feature3_recommend", {})[path] = loaded
                    return True, ""
                else:
                    return False, "模型加载失败"
            return True, ""
        
        return False, "未知的功能模块"
    except Exception as e:
        print(f"[WARNING] 加载模型失败 {path}: {e}")
        return False, str(e)


initialize_models_manager()

# ======================================
# 功能模块
# ======================================
FEATURES = {
    "feature1": {"title": "砂石种类识别"},
    "feature2": {"title": "混凝土工作性能预测"},
    "feature3": {"title": "混凝土强度预测"},
}


# ======================================
# 首页
# ======================================
MODEL_CHANGE_TIMESTAMP = time.time()

@app.get("/api/models/config")
async def get_models_config(request: Request):
    model_data = load_model_management()
    config = {}
    
    for feature in ["feature1", "feature2", "feature3_strength", "feature3_recommend"]:
        config[feature] = model_data["default_models"].get(feature, [])
    
    return {"ok": True, "config": config, "selected": SELECTED_MODELS, "last_updated": MODEL_CHANGE_TIMESTAMP}

@app.get("/api/models/changes")
async def check_model_changes(request: Request):
    return {"ok": True, "last_updated": MODEL_CHANGE_TIMESTAMP}


@app.post("/api/models/select")
async def select_model(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    module = data.get("module")
    model_path = data.get("model_path")
    if not module or not model_path:
        return {"ok": False, "error": "缺少模块或模型路径参数"}
    if not username:
        return {"ok": False, "error": "请先登录后再选择模型"}
    arch = get_model_arch(model_path, module)
    
    if module not in all_models or model_path not in all_models[module]:
        print(f"[INFO] 模型未加载，尝试动态加载: {model_path}")
        load_success, load_error = load_single_model(module, model_path, arch=arch)
        if not load_success:
            return {"ok": False, "error": f"模型加载失败: {load_error}"}
    
    SELECTED_MODELS[module] = model_path
    save_model_config()
    
    global model_sand, model_cement, concrete_model, concrete_scaler, recommend_model
    if module == "feature1":
        model_sand = all_models["feature1"][model_path]
    elif module == "feature2":
        model_cement = all_models["feature2"][model_path]
    elif module == "feature3_strength":
        concrete_model, concrete_scaler = all_models["feature3_strength"][model_path]
    elif module == "feature3_recommend":
        recommend_model = all_models["feature3_recommend"][model_path]
    
    return {"ok": True, "message": f"{module} 已切换模型: {model_path}"}


@app.post("/api/concrete/recommend")
async def recommend_concrete(request: Request, data: dict = Body(...)):
    global recommend_model
    
    session_id = request.cookies.get("session_id") if request else None
    username = active_sessions.get(session_id) if session_id else None

    # 根据传入的模型路径选择推荐模型
    model_path = data.get("model_path", None)
    active_recommend_model = recommend_model
    if model_path and model_path in all_models.get("feature3_recommend", {}):
        active_recommend_model = all_models["feature3_recommend"][model_path]
    elif model_path:
        try:
            loaded = load_concrete_recommend_model(model_path)
            if loaded:
                all_models.setdefault("feature3_recommend", {})[model_path] = loaded
                active_recommend_model = loaded
        except Exception:
            pass

    if active_recommend_model is None:
        return {"ok": False, "error": "配比推荐模型未加载"}
    
    try:
        target_strength = float(data.get("target_strength", 0))
        custom_prices = data.get("prices", {})

        # 企业专用材料价格体系
        MATERIAL_PRICES = {
            "水泥": 450, "水": 2, "粉煤灰": 280,
            "矿渣": 320, "细骨料": 80, "粗骨料": 75, "减水剂": 5500
        }

        # 应用自定义价格
        for mat, price in custom_prices.items():
            if mat in MATERIAL_PRICES:
                MATERIAL_PRICES[mat] = price

        # 国标配比范围（企业标准）
        MATERIAL_RANGES = {
            "水泥": (280, 540), "水": (150, 228),
            "粉煤灰": (0, 150), "矿渣": (0, 180),
            "细骨料": (590, 830), "粗骨料": (930, 1100), "减水剂": (0, 10)
        }

        # 环保评分权重（掺合料越多分数越高）
        ENVIRONMENTAL_WEIGHTS = {
            "水泥": -1.0,
            "粉煤灰": 0.6,
            "矿渣": 0.5
        }

        FEATURE_COLS = ["水泥", "矿渣", "粉煤灰", "水", "减水剂", "粗骨料", "细骨料"]

        import random
        from xgboost import DMatrix

        # 存储多个方案
        candidate_ratios = []

        target_low = target_strength * 1.15
        target_high = target_strength * 1.30

        # 企业级多目标优化搜索
        for _ in range(5000):
            ratio = {}
            for col in FEATURE_COLS:
                min_v, max_v = MATERIAL_RANGES[col]
                ratio[col] = round(random.uniform(min_v, max_v), 1)

            # 计算水胶比
            total_binder = ratio["水泥"] + ratio["矿渣"] + ratio["粉煤灰"]
            water_binder_ratio = ratio["水"] / total_binder if total_binder > 0 else 1.0

            # 水胶比合理性检查（0.3-0.7为合理范围）
            if water_binder_ratio < 0.3 or water_binder_ratio > 0.7:
                continue

            df_pred = pd.DataFrame([ratio])
            dmat = DMatrix(df_pred)
            pred = float(active_recommend_model.predict(dmat)[0])

            if target_low <= pred <= target_high:
                # 计算成本
                cost = sum(ratio[col] / 1000 * MATERIAL_PRICES[col] for col in FEATURE_COLS)
                cost = round(cost, 2)

                # 计算环保评分（掺合料比例）
                env_score = 0
                for mat, weight in ENVIRONMENTAL_WEIGHTS.items():
                    env_score += ratio[mat] * weight
                env_score = env_score / total_binder if total_binder > 0 else 0

                # 综合评分（成本越低越好，环保分数越高越好）
                score = cost * 0.7 - env_score * 50

                candidate_ratios.append({
                    "ratio": ratio.copy(),
                    "strength": round(pred, 1),
                    "cost": cost,
                    "score": score,
                    "water_binder_ratio": round(water_binder_ratio, 3),
                    "cement_ratio": round(ratio["水泥"] / total_binder * 100, 1) if total_binder > 0 else 100,
                    "env_score": round(env_score, 3)
                })

        if not candidate_ratios:
            return {"ok": False, "error": "未找到合规配比方案，请调整目标强度或材料价格"}

        # 按综合评分排序
        candidate_ratios.sort(key=lambda x: x["score"])

        # 返回最优方案
        best = candidate_ratios[0]["ratio"]
        best_strength = [c for c in candidate_ratios if c["ratio"] == best][0]["strength"]
        best_cost = [c for c in candidate_ratios if c["ratio"] == best][0]["cost"]
        best_wbr = [c for c in candidate_ratios if c["ratio"] == best][0]["water_binder_ratio"]
        best_cement_ratio = [c for c in candidate_ratios if c["ratio"] == best][0]["cement_ratio"]

        # 计算其他候选方案
        alternatives = []
        for c in candidate_ratios[1:4]:
            alt = c["ratio"]
            alternatives.append({
                "cement": alt["水泥"],
                "slag": alt["矿渣"],
                "fly_ash": alt["粉煤灰"],
                "water": alt["水"],
                "water_reducer": alt["减水剂"],
                "coarse_aggregate": alt["粗骨料"],
                "sand": alt["细骨料"],
                "predicted_strength": c["strength"],
                "cost": c["cost"]
            })

        recommended = {
            "target_strength": target_strength,
            "age_days": 28,
            "cement": best["水泥"],
            "slag": best["矿渣"],
            "fly_ash": best["粉煤灰"],
            "water": best["水"],
            "water_reducer": best["减水剂"],
            "coarse_aggregate": best["粗骨料"],
            "sand": best["细骨料"],
            "predicted_strength": best_strength,
            "cost": best_cost,
            "water_binder_ratio": best_wbr,
            "cement_ratio": best_cement_ratio,
            "alternatives": alternatives
        }

        # 记录使用次数
        if username and username in users:
            user_data = users[username]
            if "usage_records" not in user_data:
                user_data["usage_records"] = []
            user_data["usage_records"].append({
                "type": "feature4_recommend",
                "action": "配比推荐",
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "details": {"target_strength": target_strength}
            })
            save_users_data()
        
        # 记录日志
        if username:
            log_activity(username, "infer", {"type": "feature4_recommend", "target_strength": target_strength})

        return {"ok": True, "recommendation": recommended}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"ok": False, "error": str(e)}


# ======================================
# 首页
# ======================================
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    # 检测用户设备类型，判断是否为移动设备
    user_agent = request.headers.get("user-agent", "")
    mobile_devices = ["Android", "iPhone", "iPad", "iPod", "Windows Phone"]
    is_mobile = any(device in user_agent for device in mobile_devices)
    
    # 根据设备类型选择不同的模板
    template_name = "index.html" if is_mobile else "index_pc.html"
    
    return templates.TemplateResponse(
        template_name, {"request": request, "features": FEATURES}
    )


@app.post("/api/models/train")
async def train_new_model(data: dict = Body(...)):
    try:
        records = data.get("records", [])
        if len(records) < 5:
            return {"ok": False, "error": "训练数据不足，至少需要5条记录"}
        
        new_model_path = f"custom_model_{int(time.time())}.pkl"
        
        return {"ok": True, "message": "模型训练功能已记录", "model_path": new_model_path, "records_count": len(records)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ======================================
# 5. 认证相关路由
# ======================================

@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})

@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})

@app.get("/terms", response_class=HTMLResponse)
def terms_page(request: Request):
    return templates.TemplateResponse("terms.html", {"request": request})

@app.post("/api/login")
async def login(data: dict = Body(...)):
    username = data.get("username")
    password = data.get("password")
    
    print(f"[DEBUG] Login attempt: username={username}")
    
    if not username or not password:
        return {"ok": False, "error": "请填写账号和密码"}
    
    # 检查用户是否存在
    if username not in users:
        print(f"[DEBUG] User not found: {username}")
        return {"ok": False, "error": "账号或密码错误"}
    # 检查用户状态
    if users[username].get("status") == "banned":
        print(f"[DEBUG] User banned: {username}")
        return {"ok": False, "error": "账号已被封禁"}
    
    # 检查密码是否正确
    if users[username]["password"] != password:
        print(f"[DEBUG] Wrong password for user: {username}")
        return {"ok": False, "error": "账号或密码错误"}
    
    # 生成会话ID
    session_id = f"session_{int(time.time())}_{username}"
    active_sessions[session_id] = username
    save_sessions_data()
    
    print(f"[DEBUG] Login successful: username={username}, session_id={session_id}, active_sessions={len(active_sessions)}")
    
    # 记录登录
    try:
        log_activity(username, "login")
    except:
        pass
    
    return {"ok": True, "session_id": session_id, "username": username, "role": users[username].get("role", "user"), "display_name": users[username].get("display_name", username)}

# 会话调试API
@app.get("/api/debug/session")
async def debug_session(request: Request):
    session_id = request.cookies.get("session_id")
    username_from_session = active_sessions.get(session_id) if session_id else None
    
    print(f"[DEBUG] Session check: session_id from cookie={session_id}, username={username_from_session}")
    
    return {
        "ok": True,
        "session_id": session_id,
        "username": username_from_session,
        "role": users.get(username_from_session, {}).get("role") if username_from_session else None,
        "active_sessions_count": len(active_sessions),
        "active_sessions": list(active_sessions.keys())[:10],  # 只显示前10个会话
        "all_users": list(users.keys())
    }

@app.post("/api/register")
async def register(data: dict = Body(...)):
    global user_registration_order
    
    username = data.get("username", "").strip()
    password = data.get("password", "")

    if not username or not password:
        return {"ok": False, "error": "请填写账号和密码"}

    if len(username) < 3 or len(username) > 20:
        return {"ok": False, "error": "账号长度需在3-20个字符之间"}

    # 检查用户名是否已存在
    if username in users:
        return {"ok": False, "error": "账号已存在"}

    # 生成5位数编码
    user_code = str(user_registration_order).zfill(5)
    user_registration_order += 1

    # 自动生成昵称
    nickname = f"用户{user_code}"
    display_name = nickname
    
    # 保存用户信息
    users[username] = {
        "password": password,
        "role": "user",
        "created_at": time.time(),
        "status": "active",
        "permissions": PERMISSIONS["user"],
        "user_code": user_code,
        "display_name": display_name,
        "nickname": nickname,
        "avatar": "",
        "usage_records": [],
        "download_records": [],
        "ai_api_config": None
    }
    
    save_users_data()
    
    try:
        log_activity(username, "register", {"user_code": user_code, "nickname": nickname})
    except:
        pass
    
    return {"ok": True, "message": "注册成功", "user_code": user_code}

@app.post("/api/logout")
async def logout(request: Request):
    session_id = request.cookies.get("session_id")
    if session_id and session_id in active_sessions:
        username = active_sessions[session_id]
        # 记录登出
        try:
            log_activity(username, "logout")
        except:
            pass
        del active_sessions[session_id]
        save_sessions_data()
    return {"ok": True, "message": "登出成功"}

# 管理员页面

@app.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    # 检查是否为管理员
    if not username or users.get(username, {}).get("role") != "admin":
        return RedirectResponse("/login")
    
    # 读取日志
    logs = []
    try:
        import json
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    logs.append(json.loads(line.strip()))
                except:
                    pass
        logs.reverse()  # 最新的日志在前面
        logs = logs[:10000]  # 只保留最近10000条
    except:
        pass
    
    return templates.TemplateResponse("admin.html", {"request": request, "username": username, "users": users, "logs": logs})

# 管理员API - 获取用户列表
@app.get("/api/admin/users")
async def get_users(request: Request):
    import sys
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    print(f"\n[DEBUG] get_users() 被调用, session_id: {session_id}, admin: {username}")
    
    # 检查是否为管理员
    if not username or users.get(username, {}).get("role") != "admin":
        print(f"[DEBUG] 权限不足")
        return {"ok": False, "error": "权限不足"}
    
    print(f"[DEBUG] 当前内存中的 users.keys(): {list(users.keys())}")
    print(f"[DEBUG] 返回 {len(users)} 个用户")
    return {"ok": True, "users": users}

# 管理员API - 创建用户
@app.post("/api/admin/users")
async def create_user(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    global user_registration_order
    
    # 检查是否为管理员
    if not username or users.get(username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    new_username = data.get("username", "").strip()
    new_password = data.get("password", "")
    role = data.get("role", "user")
    nickname = data.get("nickname", "").strip()

    if not new_username or not new_password:
        return {"ok": False, "error": "请填写账号和密码"}

    if len(new_username) < 3 or len(new_username) > 20:
        return {"ok": False, "error": "账号长度需在3-20个字符之间"}

    if not nickname:
        return {"ok": False, "error": "请填写昵称"}

    if new_username in users:
        return {"ok": False, "error": "账号已存在"}
    
    # 生成5位数编码
    user_code = str(user_registration_order).zfill(5)
    user_registration_order += 1
    
    display_name = nickname
    
    users[new_username] = {
        "password": new_password,
        "role": role,
        "created_at": time.time(),
        "status": "active",
        "permissions": PERMISSIONS.get(role, PERMISSIONS["user"]),
        "user_code": user_code,
        "display_name": display_name,
        "nickname": nickname,
        "avatar": "",
        "usage_records": [],
        "download_records": [],
        "ai_api_config": None
    }

    save_users_data()
    print(f"[DEBUG] 管理员创建用户成功: {new_username}")

    try:
        log_activity(username, "create_user", {"new_username": new_username, "nickname": nickname, "role": role})
    except:
        pass
    
    return {"ok": True, "message": "用户创建成功"}

# 管理员API - 删除用户
@app.delete("/api/admin/users/{username}")
async def delete_user(username: str, request: Request = None):
    session_id = request.cookies.get("session_id")
    admin_username = active_sessions.get(session_id)
    
    # 检查是否为管理员
    if not admin_username or users.get(admin_username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    # 不能删除管理员自己
    if username == admin_username:
        return {"ok": False, "error": "不能删除自己"}
    
    # 不能删除超级管理员
    if username in SUPER_ADMINS:
        return {"ok": False, "error": "不能删除超级管理员"}
    
    if username not in users:
        return {"ok": False, "error": "用户不存在"}
    
    del users[username]
    save_users_data()
    
    # 记录删除用户
    try:
        log_activity(admin_username, "delete_user", {"deleted_username": username})
    except:
        pass
    
    return {"ok": True, "message": "用户删除成功"}

# 管理员API - 修改用户
@app.put("/api/admin/users/{username}")
async def update_user(request: Request, username: str, data: dict = Body(...)):
    print(f"\n[DEBUG] update_user 被调用: username={username}, data={data}")
    session_id = request.cookies.get("session_id")
    admin_username = active_sessions.get(session_id)
    
    # 检查是否为管理员
    if not admin_username or users.get(admin_username, {}).get("role") != "admin":
        print(f"[DEBUG] 权限不足")
        return {"ok": False, "error": "权限不足"}
    
    if username not in users:
        print(f"[DEBUG] 用户不存在")
        return {"ok": False, "error": "用户不存在"}
    
    # 不能修改超级管理员
    if username in SUPER_ADMINS:
        print(f"[DEBUG] 不能修改超级管理员")
        return {"ok": False, "error": "不能修改超级管理员"}
    
    # 更新用户信息
    new_username = data.get("new_username")
    nickname = data.get("nickname")

    if new_username and new_username != username:
        if new_username in users:
            return {"ok": False, "error": "账号已存在"}
        user_data = users.pop(username)
        username = new_username
        users[username] = user_data
    
    if nickname:
        users[username]["display_name"] = nickname
        users[username]["nickname"] = nickname

    if "password" in data and data["password"]:
        users[username]["password"] = data["password"]
        print(f"[DEBUG] 已更新密码")
    if "role" in data:
        users[username]["role"] = data["role"]
        users[username]["permissions"] = PERMISSIONS.get(data["role"], PERMISSIONS["user"])
        print(f"[DEBUG] 已更新角色为: {data['role']}")
    if "status" in data:
        users[username]["status"] = data["status"]
        print(f"[DEBUG] 已更新状态为: {data['status']}")
    
    save_users_data()
    print(f"[DEBUG] 已保存用户数据, 当前用户: {list(users.keys())}")
    
    # 记录更新用户
    try:
        log_activity(admin_username, "update_user", {"username": username, "changes": list(data.keys())})
    except:
        pass
    
    return {"ok": True, "message": "用户更新成功"}

# 管理员API - 获取日志
@app.get("/api/admin/logs")
async def get_logs(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    # 检查是否为管理员
    if not username or users.get(username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    logs = []
    try:
        import json
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    logs.append(json.loads(line.strip()))
                except:
                    pass
        logs.reverse()  # 最新的日志在前面
    except:
        pass
    
    return {"ok": True, "logs": logs}

# 个人中心页面
@app.get("/profile", response_class=HTMLResponse)
def profile_page(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    if not username:
        return RedirectResponse("/login")
    
    return templates.TemplateResponse("profile.html", {"request": request, "username": username})

# 生产录入页面
@app.get("/production", response_class=HTMLResponse)
def production_page(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    if not username:
        return RedirectResponse("/login")
    
    return templates.TemplateResponse("production.html", {"request": request, "username": username})

# 质量追溯页面
@app.get("/trace", response_class=HTMLResponse)
def trace_page(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    if not username:
        return RedirectResponse("/login")
    
    return templates.TemplateResponse("trace.html", {"request": request, "username": username})

# 优化中心页面
@app.get("/optimize", response_class=HTMLResponse)
def optimize_page(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    if not username:
        return RedirectResponse("/login")
    
    return templates.TemplateResponse("optimize.html", {"request": request, "username": username})

# 录入实测数据页面
@app.get("/actual", response_class=HTMLResponse)
def actual_page(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    if not username:
        return RedirectResponse("/login")
    
    return templates.TemplateResponse("actual.html", {"request": request, "username": username})

# 个人中心API - 获取用户信息
@app.post("/api/profile")
async def get_profile(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id") or data.get("session_id")
    session_username = active_sessions.get(session_id) if session_id else None
    target_username = data.get("username")
    
    # 只能查看自己的信息，或者管理员可以查看所有人
    if not session_username:
        return {"ok": False, "error": "未登录"}
    
    if session_username != target_username and users.get(session_username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    if target_username not in users:
        return {"ok": False, "error": "用户不存在"}
    
    user_data = users[target_username].copy()
    # 添加 username 字段
    user_data["username"] = target_username
    # 不返回密码
    if "password" in user_data:
        del user_data["password"]
    
    return {"ok": True, "user": user_data}

# 个人中心API - 更新用户信息
@app.post("/api/profile/update")
async def update_profile(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id") or data.get("session_id")
    session_username = active_sessions.get(session_id) if session_id else None
    target_username = data.get("username")
    
    print(f"调试信息: session_id={session_id}, session_username={session_username}, target_username={target_username}")
    print(f"当前用户列表: {list(users.keys())}")
    print(f"当前会话列表: {list(active_sessions.keys())}")
    
    # 如果 session_username 不存在，但 target_username 存在于 users 中，尝试直接使用 target_username
    # 这是为了处理会话过期但用户还在登录状态的情况
    if not session_username and target_username in users:
        print(f"会话不存在，但用户存在，尝试直接使用: {target_username}")
        session_username = target_username
    
    if not session_username:
        return {"ok": False, "error": "未登录"}
    
    # 只能修改自己的信息，或者管理员可以修改所有人
    if session_username != target_username and users.get(session_username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    if target_username not in users:
        return {"ok": False, "error": f"用户不存在: {target_username}"}
    
    # 修改密码
    if "current_password" in data and "new_password" in data:
        # 超级管理员不能修改密码
        if target_username == "admin":
            return {"ok": False, "error": "超级管理员不能修改密码"}
        
        if users[target_username]["password"] != data["current_password"]:
            return {"ok": False, "error": "当前密码错误"}
        
        # 验证密码可重复，这里不需要额外验证，直接允许修改
        users[target_username]["password"] = data["new_password"]
        save_users_data()
        log_activity(session_username, "change_password", {"target": target_username})
        return {"ok": True, "message": "密码修改成功"}
    
    # 修改显示名称（同时同步更新用户名，保持两者一致）
    if "display_name" in data:
        new_display_name = data["display_name"].strip()
        if not new_display_name:
            return {"ok": False, "error": "显示名称不能为空"}
        
        # 检查显示名称是否重复（排除自己）
        for username, user_data in users.items():
            if username != target_username and user_data.get("display_name") == new_display_name:
                return {"ok": False, "error": "该显示名称已被使用"}
        
        # 检查新的用户名是否重复
        if new_display_name in users and new_display_name != target_username:
            return {"ok": False, "error": "该账号已被使用"}
        
        # 如果新名称和旧用户名不一样，重命名整个用户 key
        if new_display_name != target_username:
            user_data = users.pop(target_username)
            user_data["display_name"] = new_display_name
            user_data["nickname"] = new_display_name
            users[new_display_name] = user_data

            # 同步更新会话
            for session_id, session_username in list(active_sessions.items()):
                if session_username == target_username:
                    active_sessions[session_id] = new_display_name

            save_users_data()
            log_activity(session_username, "update_username_and_display_name", {"old": target_username, "new": new_display_name})
            return {"ok": True, "message": "名称修改成功", "new_username": new_display_name}
        else:
            # 只是名称没变，但还是要保存
            users[target_username]["display_name"] = new_display_name
            users[target_username]["nickname"] = new_display_name
            save_users_data()
            log_activity(session_username, "update_display_name", {"target": target_username, "new_name": new_display_name})
            return {"ok": True, "message": "名称修改成功"}
    
    # 修改头像
    if "avatar" in data:
        users[target_username]["avatar"] = data["avatar"]
        save_users_data()
        log_activity(session_username, "update_avatar", {"target": target_username})
        return {"ok": True, "message": "头像修改成功"}
    
    return {"ok": False, "error": "没有要修改的内容"}

# 个人中心API - 删除账号
@app.post("/api/profile/delete")
async def delete_account(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id") or data.get("session_id")
    session_username = active_sessions.get(session_id) if session_id else None
    target_username = data.get("username")
    
    if not session_username:
        return {"ok": False, "error": "未登录"}
    
    # 只能删除自己的账号，或者管理员可以删除所有人
    if session_username != target_username and users.get(session_username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    if target_username not in users:
        return {"ok": False, "error": "用户不存在"}
    
    # 不能删除管理员自己
    if target_username == session_username and users[session_username].get("role") == "admin":
        # 如果是管理员自己删除自己的账号，检查是否还有其他管理员
        admin_count = sum(1 for u in users.values() if u.get("role") == "admin")
        if admin_count <= 1:
            return {"ok": False, "error": "不能删除最后一个管理员账号"}
    
    # 删除用户
    del users[target_username]
    save_users_data()
    
    # 如果删除的是当前登录用户，清除会话
    if target_username == session_username:
        if session_id in active_sessions:
            del active_sessions[session_id]
    
    log_activity(session_username, "delete_account", {"deleted": target_username})
    
    return {"ok": True, "message": "账号已注销"}

# 建议文件操作
def load_suggestions():
    import json
    try:
        if os.path.exists(SUGGESTIONS_FILE):
            with open(SUGGESTIONS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
    except:
        return []

def save_suggestions(suggestions):
    import json
    try:
        with open(SUGGESTIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(suggestions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存建议失败: {e}")

# 个人中心API - 提交建议
@app.post("/api/suggestion")
async def submit_suggestion(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id") or data.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    if not username:
        return {"ok": False, "error": "请先登录"}
    
    suggestion_content = data.get("content", "").strip()
    if not suggestion_content:
        return {"ok": False, "error": "建议内容不能为空"}
    
    import json
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    suggestion = {
        "id": f"sug_{int(time.time())}_{username}",
        "username": username,
        "display_name": users.get(username, {}).get("display_name", username),
        "user_code": users.get(username, {}).get("user_code", ""),
        "role": users.get(username, {}).get("role", "user"),
        "content": suggestion_content,
        "timestamp": timestamp,
        "replies": [],
        "status": "pending"
    }
    
    suggestions = load_suggestions()
    suggestions.insert(0, suggestion)
    save_suggestions(suggestions)
    
    log_activity(username, "submit_suggestion", {"suggestion_id": suggestion["id"], "content_length": len(suggestion_content)})
    
    return {"ok": True, "message": "建议已提交", "id": suggestion["id"]}

# 管理员API - 获取建议列表
@app.get("/api/admin/suggestions")
async def get_suggestions(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    if not username or users.get(username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    suggestions = load_suggestions()
    return {"ok": True, "suggestions": suggestions}

# 管理员API - 回复建议
@app.post("/api/admin/suggestions/{suggestion_id}/reply")
async def reply_suggestion(request: Request, suggestion_id: str, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    if not username or users.get(username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    reply_content = data.get("content", "").strip()
    if not reply_content:
        return {"ok": False, "error": "回复内容不能为空"}
    
    suggestions = load_suggestions()
    
    for sug in suggestions:
        if sug["id"] == suggestion_id:
            import json
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            reply = {
                "admin_username": username,
                "admin_display_name": users.get(username, {}).get("display_name", username),
                "content": reply_content,
                "timestamp": timestamp
            }
            
            if "replies" not in sug:
                sug["replies"] = []
            sug["replies"].append(reply)
            sug["status"] = "replied"
            
            save_suggestions(suggestions)
            log_activity(username, "reply_suggestion", {"suggestion_id": suggestion_id, "reply_content": reply_content})
            
            # 创建回复信件发送给用户
            mail_content = {
                "user_suggestion": sug["content"],
                "admin_reply": reply_content
            }
            
            send_mail(
                recipient_username=sug["username"],
                sender_username=username,
                sender_display_name=users.get(username, {}).get("display_name", username),
                title="您的建议已收到回复",
                content=mail_content,
                mail_type="suggestion_reply"
            )
            
            return {"ok": True, "message": "回复成功"}
    
    return {"ok": False, "error": "建议不存在"}

# 收件箱文件操作
def load_mailbox():
    import json
    try:
        if os.path.exists(MAILBOX_FILE):
            with open(MAILBOX_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
    except:
        return []

def save_mailbox(mailbox):
    import json
    try:
        with open(MAILBOX_FILE, "w", encoding="utf-8") as f:
            json.dump(mailbox, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存收件箱失败: {e}")

def send_mail(recipient_username, sender_username, sender_display_name, title, content, mail_type="system"):
    import json
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    mail = {
        "id": f"mail_{int(time.time())}_{recipient_username}",
        "recipient_username": recipient_username,
        "sender_username": sender_username,
        "sender_display_name": sender_display_name,
        "title": title,
        "content": content,
        "mail_type": mail_type,
        "timestamp": timestamp,
        "is_read": False
    }
    
    mailbox = load_mailbox()
    mailbox.insert(0, mail)
    save_mailbox(mailbox)
    
    log_activity(sender_username, "send_mail", {"recipient": recipient_username, "title": title})

# 获取用户收件箱
@app.get("/api/mailbox")
async def get_mailbox(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    if not username:
        return {"ok": False, "error": "请先登录"}
    
    mailbox = load_mailbox()
    user_mails = [mail for mail in mailbox if mail.get("recipient_username") == username]
    
    unread_count = sum(1 for mail in user_mails if not mail.get("is_read"))
    
    return {"ok": True, "mails": user_mails, "unread_count": unread_count}

# 标记邮件已读
@app.post("/api/mailbox/{mail_id}/read")
async def mark_mail_read(mail_id: str, request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    if not username:
        return {"ok": False, "error": "请先登录"}
    
    mailbox = load_mailbox()
    
    for mail in mailbox:
        if mail["id"] == mail_id and mail.get("recipient_username") == username:
            mail["is_read"] = True
            save_mailbox(mailbox)
            return {"ok": True, "message": "已标记已读"}
    
    return {"ok": False, "error": "邮件不存在"}

# 删除邮件
@app.delete("/api/mailbox/{mail_id}")
async def delete_mail(mail_id: str, request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    if not username:
        return {"ok": False, "error": "请先登录"}
    
    mailbox = load_mailbox()
    mailbox = [mail for mail in mailbox if not (mail["id"] == mail_id and mail.get("recipient_username") == username)]
    save_mailbox(mailbox)
    
    log_activity(username, "delete_mail", {"mail_id": mail_id})
    return {"ok": True, "message": "删除成功"}

# 管理员获取所有邮件（用于管理后台）
@app.get("/api/admin/mailbox")
async def get_admin_mailbox(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    if not username or users.get(username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    mailbox = load_mailbox()
    return {"ok": True, "mails": mailbox}

@app.get("/f/{feature}", response_class=HTMLResponse)
def feature_page(feature: str, request: Request):
    if feature not in FEATURES:
        # 检测用户设备类型，判断是否为移动设备
        user_agent = request.headers.get("user-agent", "")
        mobile_devices = ["Android", "iPhone", "iPad", "iPod", "Windows Phone"]
        is_mobile = any(device in user_agent for device in mobile_devices)
        template_name = "index.html" if is_mobile else "index_pc.html"
        
        return templates.TemplateResponse(
            template_name, {"request": request, "features": FEATURES, "error": "未知功能"}, status_code=404
        )
    
    # 检测用户设备类型，判断是否为移动设备
    user_agent = request.headers.get("user-agent", "")
    mobile_devices = ["Android", "iPhone", "iPad", "iPod", "Windows Phone"]
    is_mobile = any(device in user_agent for device in mobile_devices)
    
    # 根据设备类型选择不同的模板
    if is_mobile:
        tpl = f"{feature}.html"
    else:
        # 检查是否存在电脑版模板，如果不存在则使用移动版模板
        pc_tpl = f"{feature}_pc.html"
        import os
        if os.path.exists(os.path.join("templates", pc_tpl)):
            tpl = pc_tpl
        else:
            tpl = f"{feature}.html"
    
    return templates.TemplateResponse(
        tpl, {"request": request, "feature": feature, "meta": FEATURES[feature]}
    )


# ======================
# ✅ 混凝土单条预测
# ======================
@app.post("/api/concrete/predict_single")
async def concrete_single(request: Request, data: dict = Body(...)):
    global concrete_model, concrete_scaler
    
    try:
        session_id = request.cookies.get("session_id") if request else None
        username = active_sessions.get(session_id) if session_id else None

        # 从请求中提取模型路径，不传入 DataFrame
        model_path = data.pop("model_path", None)

        # 根据传入的模型路径选择模型
        active_model = concrete_model
        active_scaler = concrete_scaler
        if model_path and model_path in all_models.get("feature3_strength", {}):
            active_model, active_scaler = all_models["feature3_strength"][model_path]
        elif model_path:
            # 尝试动态加载
            try:
                loaded, scaler = load_concrete_strength_model(model_path)
                if loaded:
                    all_models.setdefault("feature3_strength", {})[model_path] = (loaded, scaler)
                    active_model, active_scaler = loaded, scaler
            except Exception:
                pass  # 加载失败则使用默认模型

        if active_model is None or active_scaler is None:
            return {"ok": False, "error": "混凝土模型未加载"}
        
        df = pd.DataFrame([data])
        
        df["水胶比"] = df["水"] / (df["水泥"] + df["矿渣"] + df["粉煤灰"] + 1e-6)
        df["骨灰比"] = df["细骨料"] / (df["粗骨料"] + 1e-6)
        
        x = active_scaler.transform(df)
        
        pred = active_model.predict(x)[0]
        
        if username:
            log_activity(username, "混凝土单条预测", {"输入": data, "预测结果": round(float(pred), 2)}, "concrete")
        
        return {
            "ok": True,
            "输入参数": data,
            "预测抗压强度(MPa)": round(float(pred), 2)
        }
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        return {"ok": False, "error": str(e), "detail": error_detail[:500]}


# ======================
# ✅ 砂石识别批量预测
# ======================
@app.post("/api/feature1/batch")
async def feature1_batch(request: Request, files: list[UploadFile] = File(...), model: str = Form("default")):
    global model_sand, all_models
    
    session_id = request.cookies.get("session_id") if request else None
    username = active_sessions.get(session_id) if session_id else None
    
    # 根据 model 参数选择模型
    if model != "default":
        if model in all_models.get("feature1", {}):
            current_model = all_models["feature1"][model]
        else:
            norm_path = normalize_model_path(model)
            arch = get_model_arch(model, "feature1")
            loaded = load_sand_model(norm_path, arch=arch)
            if loaded:
                all_models.setdefault("feature1", {})[model] = loaded
                current_model = loaded
            else:
                return {"ok": False, "error": f"所选模型加载失败，请确认文件路径 '{model}' 正确"}
    else:
        current_model = model_sand

    if current_model is None:
        return {"ok": False, "error": "砂石模型未加载"}
    
    # 支持的图片文件扩展名
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    
    try:
        results = []
        for file in files:
            file_bytes = await file.read()
            
            # 检查文件扩展名
            filename = file.filename
            ext = os.path.splitext(filename)[1].lower()
            
            if ext not in image_extensions:
                results.append({
                    "文件名": filename,
                    "预测类别": "非图片文件",
                    "置信度": "非图片文件"
                })
                continue
            
            try:
                image = Image.open(io.BytesIO(file_bytes)).convert('RGB')
                patches = split_cross_4(image)
                patch_results = []
                for p in patches:
                    cls_idx, conf = predict_image_patch(current_model, p, transform)
                    patch_results.append((cls_idx, conf))
                best_idx, best_conf = max(patch_results, key=lambda x: x[1])
                final_label = CLASS_NAMES[best_idx]
                results.append({
                    "文件名": filename,
                    "预测类别": final_label,
                    "置信度": round(best_conf, 4)
                })
            except Exception as e:
                results.append({
                    "文件名": filename,
                    "预测类别": f"处理失败:{str(e)}",
                    "置信度": f"处理失败:{str(e)}"
                })
        
        if username:
            log_activity(username, "砂石批量识别", {"记录数": len(results)}, "sand")
        
        return {"ok": True, "结果": results}
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        return {"ok": False, "error": str(e), "detail": error_detail[:500]}


# ======================
# ✅ 水泥指标批量预测
# ======================
@app.post("/api/feature2/batch")
async def feature2_batch(request: Request, files: list[UploadFile] = File(...), model: str = Form("default"), frame_skip: str = Form("10")):
    global model_cement, all_models
    
    session_id = request.cookies.get("session_id") if request else None
    username = active_sessions.get(session_id) if session_id else None
    
    # 根据 model 参数选择模型
    if model != "default":
        if model in all_models.get("feature2", {}):
            current_model = all_models["feature2"][model]
        else:
            norm_path = normalize_model_path(model)
            arch = get_model_arch(model, "feature2")
            loaded = load_cement_model(norm_path, arch=arch)
            if loaded:
                all_models.setdefault("feature2", {})[model] = loaded
                current_model = loaded
            else:
                return {"ok": False, "error": f"所选模型加载失败，请确认文件路径 '{model}' 正确"}
    else:
        current_model = model_cement

    if current_model is None:
        return {"ok": False, "error": "水泥模型未加载"}
    
    # 选择对应的 transform
    use_norm = True
    if model != "default":
        for model_info in MODELS_CONFIG.get("feature2", []):
            if model_info["path"] == model:
                use_norm = model_info.get("use_normalize", True)
                break
    
    if use_norm:
        chosen_transform = transform
    else:
        chosen_transform = cement_transform
    
    try:
        skip = int(frame_skip)
    except:
        skip = FRAME_SKIP
    
    # 支持的视频文件扩展名
    video_extensions = {".mp4", ".avi", ".mov", ".flv", ".mkv"}
    
    try:
        results = []
        for idx, file in enumerate(files):
            file_bytes = await file.read()
            
            # 检查文件扩展名
            filename = file.filename
            ext = os.path.splitext(filename)[1].lower()
            
            if ext not in video_extensions:
                results.append({
                    "文件名": filename,
                    "Slump": "非视频文件",
                    "Slump_flow": "非视频文件",
                    "Cohesion": "非视频文件",
                    "Aggregate_coating": "非视频文件"
                })
                continue
            
            try:
                # 生成唯一的临时文件名，只使用文件名部分
                import uuid
                temp_filename = f"temp_batch_{uuid.uuid4().hex}_{os.path.basename(filename)}"
                
                with open(temp_filename, "wb") as f:
                    f.write(file_bytes)
                
                cap = cv2.VideoCapture(temp_filename)
                predictions = []
                frame_count = 0
                while True:
                    ret, frame = cap.read()
                    if not ret: break
                    if frame_count % skip == 0:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        image = Image.fromarray(frame_rgb).convert("RGB")
                        tensor = chosen_transform(image).unsqueeze(0)
                        with torch.no_grad():
                            out = current_model(tensor).squeeze(0).numpy()
                        predictions.append(out)
                    frame_count += 1
                cap.release()
                
                # 删除临时文件
                if os.path.exists(temp_filename):
                    try:
                        os.remove(temp_filename)
                    except:
                        pass
                
                if len(predictions) == 0:
                    results.append({
                        "文件名": filename,
                        "Slump": "视频读取失败",
                        "Slump_flow": "视频读取失败",
                        "Cohesion": "视频读取失败",
                        "Aggregate_coating": "视频读取失败"
                    })
                else:
                    avg = np.mean(predictions, axis=0)
                    results.append({
                        "文件名": filename,
                        "Slump": round(float(avg[0]), 4),
                        "Slump_flow": round(float(avg[1]), 4),
                        "Cohesion": round(float(avg[2]), 4),
                        "Aggregate_coating": round(float(avg[3]), 4)
                    })
            except Exception as e:
                results.append({
                    "文件名": filename,
                    "Slump": f"处理失败:{str(e)}",
                    "Slump_flow": f"处理失败:{str(e)}",
                    "Cohesion": f"处理失败:{str(e)}",
                    "Aggregate_coating": f"处理失败:{str(e)}"
                })
        
        if username:
            log_activity(username, "水泥批量预测", {"记录数": len(results)}, "cement")
        
        return {"ok": True, "结果": results}
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        return {"ok": False, "error": str(e), "detail": error_detail[:500]}


# ======================
# ✅ 混凝土Excel批量预测
# ======================
@app.post("/api/concrete/predict_batch")
async def concrete_batch(request: Request, file: UploadFile = File(...), model_path: str = Form("")):
    global concrete_model, concrete_scaler
    
    session_id = request.cookies.get("session_id") if request else None
    username = active_sessions.get(session_id) if session_id else None

    # 根据传入的模型路径选择模型
    active_model = concrete_model
    active_scaler = concrete_scaler
    if model_path and model_path in all_models.get("feature3_strength", {}):
        active_model, active_scaler = all_models["feature3_strength"][model_path]
    elif model_path:
        try:
            loaded, scaler = load_concrete_strength_model(model_path)
            if loaded:
                all_models.setdefault("feature3_strength", {})[model_path] = (loaded, scaler)
                active_model, active_scaler = loaded, scaler
        except Exception:
            pass

    if active_model is None or active_scaler is None:
        return {"ok": False, "error": "混凝土模型未加载"}
    
    try:
        content = await file.read()
        df_in = pd.read_excel(io.BytesIO(content), engine='openpyxl')
        df_in.columns = ["水泥", "矿渣", "粉煤灰", "水", "减水剂", "粗骨料", "细骨料", "龄期"]
        df_in["水胶比"] = df_in["水"] / (df_in["水泥"] + df_in["矿渣"] + df_in["粉煤灰"] + 1e-6)
        df_in["骨灰比"] = df_in["细骨料"] / (df_in["粗骨料"] + 1e-6)
        x = active_scaler.transform(df_in)
        preds = active_model.predict(x)
        df_out = df_in.copy()
        df_out["预测强度(MPa)"] = np.round(preds, 2)
        
        if username:
            log_activity(username, "混凝土批量预测", {"记录数": len(df_out)}, "concrete")
        
        return {"ok": True, "数据": df_out.to_dict(orient="records")}
    except Exception as e:
        import traceback
        return {"ok": False, "error": "Excel格式错误或内容异常：" + str(e)}


# ======================
# ✅ 修复：下载Excel结果（中文文件名不报错）
# ======================
@app.post("/api/concrete/download")
async def concrete_download(request: Request, data: dict = Body(...)):
    # 获取当前登录用户
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    try:
        df = pd.DataFrame(data["数据"])
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        buf.seek(0)

        # 记录下载日志
        if username:
            log_download(username, "混凝土强度预测结果.xlsx", f"{len(df)}条记录", "feature3_strength")

        # 修复中文编码问题
        filename = "混凝土强度预测结果.xlsx"
        filename_quoted = urllib.parse.quote(filename, encoding="utf-8")

        headers = {
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename_quoted}"
        }

        return StreamingResponse(
            io.BytesIO(buf.getvalue()),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers=headers
        )
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"导出失败：{str(e)}"})


# ======================
# 批量结果下载接口（砂石识别）
# ======================
@app.post("/api/feature1/download")
async def feature1_download(request: Request, data: dict = Body(...)):
    # 获取当前登录用户
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    try:
        df = pd.DataFrame(data["数据"])
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        buf.seek(0)

        # 记录下载日志
        if username:
            log_download(username, "砂石识别批量结果.xlsx", f"{len(df)}条记录", "feature1")

        filename = "砂石识别批量结果.xlsx"
        filename_quoted = urllib.parse.quote(filename, encoding="utf-8")

        headers = {
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename_quoted}"
        }

        return StreamingResponse(
            io.BytesIO(buf.getvalue()),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers=headers
        )
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"导出失败：{str(e)}"})


# ======================
# 批量结果下载接口（混凝土工作性能预测）
# ======================
@app.post("/api/feature2/download")
async def feature2_download(request: Request, data: dict = Body(...)):
    # 获取当前登录用户
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id) if session_id else None
    
    try:
        df = pd.DataFrame(data["数据"])
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        buf.seek(0)

        # 记录下载日志
        if username:
            log_download(username, "混凝土工作性能预测批量结果.xlsx", f"{len(df)}条记录", "feature2")

        filename = "混凝土工作性能预测批量结果.xlsx"
        filename_quoted = urllib.parse.quote(filename, encoding="utf-8")

        headers = {
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename_quoted}"
        }

        return StreamingResponse(
            io.BytesIO(buf.getvalue()),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers=headers
        )
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"导出失败：{str(e)}"})


# ======================
# 知识库保存接口
# ======================
KNOWLEDGE_FILE = "static/js/ai_knowledge.js"
BACKUP_FILE = "static/js/ai_knowledge_backup.txt"

@app.post("/api/knowledge/save")
async def save_knowledge(data: dict = Body(...)):
    try:
        content = data.get("content", "")
        
        # 更新 JS 文件中的 AI_KNOWLEDGE 变量
        js_content = f'''// AI助手知识库
const AI_KNOWLEDGE = `{content}`

// 导出
if (typeof module !== 'undefined' && module.exports) {{
    module.exports = AI_KNOWLEDGE;
}}
'''
        
        # 写入 JS 文件
        with open(KNOWLEDGE_FILE, "w", encoding="utf-8") as f:
            f.write(js_content)
        
        # 同时备份到 txt 文件
        with open(BACKUP_FILE, "w", encoding="utf-8") as f:
            f.write(content)
        
        return JSONResponse({"ok": True, "message": "知识库已保存"})
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"保存失败：{str(e)}"})


@app.get("/api/knowledge/load")
async def load_knowledge():
    try:
        try:
            with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
                content = f.read()
            # 提取 AI_KNOWLEDGE 的内容
            import re
            match = re.search(r'const AI_KNOWLEDGE = `([^`]*)`', content)
            if match:
                return JSONResponse({"ok": True, "content": match.group(1)})
        except:
            pass
        
        try:
            with open(BACKUP_FILE, "r", encoding="utf-8") as f:
                content = f.read()
            return JSONResponse({"ok": True, "content": content})
        except:
            pass
        
        return JSONResponse({"ok": True, "content": ""})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})

# ==================== AI API 配置 API ====================

# 管理员获取所有API配置
@app.get("/api/admin/ai-api/config")
async def get_admin_ai_api_config(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})
    config = load_ai_api_config()
    for cfg in config.get("configs", []):
        if cfg.get("api_key"):
            key = cfg["api_key"]
            if len(key) > 8:
                cfg["api_key_masked"] = key[:4] + "****" + key[-4:]
            else:
                cfg["api_key_masked"] = "****"
    default_id = config.get("default", {}).get("id", "") if config.get("default") else ""
    return JSONResponse({"ok": True, "configs": config.get("configs", []), "default_id": default_id})

# 管理员添加新的API配置
@app.post("/api/admin/ai-api/config")
async def add_ai_api_config(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})

    config = load_ai_api_config()
    new_config = {
        "id": f"config_{int(time.time())}",
        "name": data.get("name", f"配置 {len(config.get('configs', [])) + 1}"),
        "provider": data.get("provider", "custom"),
        "api_key": data.get("api_key", ""),
        "base_url": data.get("base_url", ""),
        "model": data.get("model", ""),
        "temperature": float(data.get("temperature", 0.7)),
        "max_tokens": int(data.get("max_tokens", 2000))
    }
    if "configs" not in config:
        config["configs"] = []
    config["configs"].append(new_config)

    if not config.get("default"):
        config["default"] = new_config

    save_ai_api_config(config)
    log_activity(username, "添加AI API配置", {"name": new_config["name"]})
    return JSONResponse({"ok": True, "message": "配置已添加", "config": new_config})

# 管理员编辑API配置
@app.put("/api/admin/ai-api/config/{config_id}")
async def edit_ai_api_config(config_id: str, request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})

    config = load_ai_api_config()
    configs = config.get("configs", [])
    target = None
    for cfg in configs:
        if cfg.get("id") == config_id:
            target = cfg
            break
    if not target:
        return JSONResponse({"ok": False, "error": "配置不存在"})

    target["name"] = data.get("name", target.get("name", ""))
    target["provider"] = data.get("provider", target.get("provider", "custom"))
    if data.get("api_key"):
        target["api_key"] = data["api_key"]
    target["base_url"] = data.get("base_url", target.get("base_url", ""))
    target["model"] = data.get("model", target.get("model", ""))
    target["temperature"] = float(data.get("temperature", target.get("temperature", 0.7)))
    target["max_tokens"] = int(data.get("max_tokens", target.get("max_tokens", 2000)))

    save_ai_api_config(config)
    log_activity(username, "编辑AI API配置", {"name": target["name"]})
    return JSONResponse({"ok": True, "message": "配置已更新", "config": target})

# 管理员设为默认
@app.post("/api/admin/ai-api/config/{config_id}/set-default")
async def set_default_ai_api_config(config_id: str, request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})

    config = load_ai_api_config()
    configs = config.get("configs", [])
    target = None
    for cfg in configs:
        if cfg.get("id") == config_id:
            target = cfg
            break
    if not target:
        return JSONResponse({"ok": False, "error": "配置不存在"})

    config["default"] = target
    save_ai_api_config(config)
    log_activity(username, "设置默认AI API配置", {"name": target["name"]})
    return JSONResponse({"ok": True, "message": f'已将「{target["name"]}」设为默认'})

# 管理员删除API配置
@app.delete("/api/admin/ai-api/config/{config_id}")
async def delete_ai_api_config(config_id: str, request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})

    config = load_ai_api_config()
    configs = config.get("configs", [])
    deleted_name = None
    new_configs = []
    for cfg in configs:
        if cfg.get("id") == config_id:
            deleted_name = cfg.get("name")
        else:
            new_configs.append(cfg)
    config["configs"] = new_configs

    if config.get("default", {}).get("id") == config_id:
        if new_configs:
            config["default"] = new_configs[0]
        else:
            config["default"] = None

    save_ai_api_config(config)
    log_activity(username, "删除AI API配置", {"name": deleted_name})
    return JSONResponse({"ok": True, "message": "配置已删除"})

# 测试API连通性（管理员和用户都可以用）
@app.post("/api/admin/ai-api/config/test")
async def test_ai_api_connection(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username:
        return JSONResponse({"ok": False, "error": "请先登录"})

    base_url = data.get("base_url", "").strip()
    api_key = data.get("api_key", "").strip()
    model_name = data.get("model", "").strip()

    if not base_url:
        return JSONResponse({"ok": False, "error": "API地址不能为空"})
    if not api_key:
        return JSONResponse({"ok": False, "error": "API密钥不能为空"})
    if not model_name:
        return JSONResponse({"ok": False, "error": "模型名称不能为空"})

    import urllib.request
    import urllib.error
    import ssl
    import json

    test_url = base_url.rstrip("/")
    if not test_url.endswith("/chat/completions"):
        test_url += "/chat/completions"

    test_payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": "你好，请用一句话介绍你自己"}],
        "max_tokens": 50,
        "temperature": 0.7
    }

    result_data = {
        "ok": False,
        "url": base_url,
        "model": model_name,
        "latency_ms": 0,
        "response_preview": "",
        "error_detail": ""
    }

    try:
        import time
        start_time = time.time()

        req_data = json.dumps(test_payload).encode("utf-8")
        req = urllib.request.Request(
            test_url,
            data=req_data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            },
            method="POST"
        )

        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
            elapsed_ms = int((time.time() - start_time) * 1000)
            result_data["latency_ms"] = elapsed_ms
            body = resp.read().decode("utf-8")
            resp_json = json.loads(body)

            if "choices" in resp_json and len(resp_json["choices"]) > 0:
                content = resp_json["choices"][0].get("message", {}).get("content", "")
                result_data["ok"] = True
                result_data["response_preview"] = content[:100] + ("..." if len(content) > 100 else "")
                result_data["message"] = f"连接成功！响应时间 {elapsed_ms}ms"
            elif "error" in resp_json:
                err = resp_json["error"]
                err_msg = err.get("message", json.dumps(err, ensure_ascii=False))
                result_data["error_detail"] = err_msg
                result_data["message"] = f"API返回错误：{err_msg[:200]}"
            else:
                result_data["error_detail"] = body[:300]
                result_data["message"] = f"API响应格式异常：{body[:200]}"

    except urllib.error.HTTPError as e:
        elapsed_ms = int((time.time() - start_time) * 1000)
        result_data["latency_ms"] = elapsed_ms
        err_body = ""
        try:
            err_body = e.read().decode("utf-8")[:500]
        except:
            pass
        status_map = {
            401: "认证失败(401)：API密钥错误或已过期",
            403: "权限不足(403)：该密钥无权访问此接口",
            404: "地址不存在(404)：请检查API地址是否正确",
            429: "请求过于频繁(429)：已达速率限制",
            500: "服务器内部错误(500)：API服务商异常",
            502: "网关错误(502)：API服务不可用",
            503: "服务不可用(503)：API服务暂时过载",
        }
        msg = status_map.get(e.code, f"HTTP错误({e.code})")
        detail = err_body if err_body else str(e)
        result_data["error_detail"] = detail
        result_data["message"] = msg + (" - " + detail[:150] if detail else "")

    except urllib.error.URLError as e:
        reason = str(e.reason)
        if "Connection refused" in reason:
            result_data["message"] = "连接被拒绝：目标服务器拒绝连接，请检查API地址和端口是否正确"
        elif "Name or service not known" in reason or "getaddrinfo failed" in reason:
            result_data["message"] = "DNS解析失败：无法解析域名，请检查API地址是否正确"
        elif "timed out" in reason.lower():
            result_data["message"] = "连接超时：无法在规定时间内连接到服务器"
        elif "SSL" in reason:
            result_data["message"] = f"SSL证书错误：{reason}"
        else:
            result_data["message"] = f"网络连接失败：{reason}"
        result_data["error_detail"] = reason

    except Exception as e:
        elapsed_ms = int((time.time() - start_time) * 1000)
        result_data["latency_ms"] = elapsed_ms
        err_msg = str(e)
        if "timed out" in err_msg.lower():
            result_data["message"] = "请求超时：服务器响应时间过长（>15秒），可能是网络问题或API服务繁忙"
        else:
            result_data["message"] = f"测试失败：{err_msg[:200]}"
        result_data["error_detail"] = err_msg

    log_activity(username, "测试AI API连接", {
        "model": model_name, "ok": result_data["ok"],
        "latency": result_data["latency_ms"]
    })
    return JSONResponse(result_data)

# 用户获取API配置（优先自己的，然后是默认的）
@app.get("/api/user/ai-api/config")
async def get_user_ai_api_config(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username:
        return JSONResponse({"ok": False, "error": "请先登录"})
    
    user_data = users.get(username, {})
    user_config = user_data.get("ai_api_config")
    system_config = load_ai_api_config()
    
    if user_config:
        config = user_config.copy()
        config["using_default"] = False
    else:
        default_config = system_config.get("default")
        if default_config:
            config = default_config.copy()
            config["using_default"] = True
        else:
            # 如果没有默认配置，使用一个空的自定义配置
            config = {
                "provider": "custom",
                "api_key": "",
                "base_url": "",
                "model": "",
                "temperature": 0.7,
                "max_tokens": 2000,
                "using_default": False
            }
    
    # 掩码API密钥
    if config.get("api_key"):
        key = config["api_key"]
        if len(key) > 8:
            config["api_key_masked"] = key[:4] + "****" + key[-4:]
        else:
            config["api_key_masked"] = "****"
    
    # 添加所有可用的API配置
    available_configs = system_config.get("configs", [])
    for cfg in available_configs:
        if cfg.get("api_key"):
            key = cfg["api_key"]
            if len(key) > 8:
                cfg["api_key_masked"] = key[:4] + "****" + key[-4:]
            else:
                cfg["api_key_masked"] = "****"
    
    return JSONResponse({"ok": True, "config": config, "available_configs": available_configs})

# 用户保存自己的API配置
@app.post("/api/user/ai-api/config")
async def save_user_ai_api_config(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username:
        return JSONResponse({"ok": False, "error": "请先登录"})
    
    user_data = users.get(username)
    if not user_data:
        return JSONResponse({"ok": False, "error": "用户不存在"})
    
    # 检查是否选择了系统配置
    if "config_id" in data and data["config_id"]:
        # 加载系统配置
        system_config = load_ai_api_config()
        # 找到对应的配置
        selected_config = None
        for cfg in system_config.get("configs", []):
            if cfg.get("id") == data["config_id"]:
                selected_config = cfg
                break
        if selected_config:
            # 保存用户配置
            user_data["ai_api_config"] = selected_config.copy()
    else:
        # 保存自定义配置
        user_data["ai_api_config"] = {
            "provider": data.get("provider", "openai"),
            "api_key": data.get("api_key", ""),
            "base_url": data.get("base_url", "https://api.openai.com/v1"),
            "model": data.get("model", "gpt-3.5-turbo"),
            "temperature": data.get("temperature", 0.7),
            "max_tokens": data.get("max_tokens", 2000)
        }
    
    save_users_data()
    log_activity(username, "更新个人AI API配置")
    return JSONResponse({"ok": True, "message": "配置已保存"})

# 用户重置为默认配置
@app.delete("/api/user/ai-api/config")
async def reset_user_ai_api_config(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username:
        return JSONResponse({"ok": False, "error": "请先登录"})
    
    user_data = users.get(username)
    if not user_data:
        return JSONResponse({"ok": False, "error": "用户不存在"})
    
    user_data["ai_api_config"] = None
    save_users_data()
    log_activity(username, "重置AI API配置为默认")
    return JSONResponse({"ok": True, "message": "已重置为默认配置"})

# ==================== 模型管理 API ====================

# 管理员获取模型管理数据
@app.get("/api/admin/models")
async def get_admin_models(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})
    
    model_data = load_model_management()
    return JSONResponse({"ok": True, "data": model_data})

# 管理员添加默认模型
@app.post("/api/admin/models/default")
async def add_default_model(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})
    
    feature = data.get("feature")
    name = data.get("name")
    path = data.get("path")
    arch = data.get("arch", "")
    if not feature or not name or not path:
        return JSONResponse({"ok": False, "error": "参数不完整"})
    
    model_data = load_model_management()
    model_id = f"default_{int(time.time())}"
    
    new_model = {
        "id": model_id,
        "name": name,
        "path": path,
        "arch": arch,
        "is_default": len(model_data["default_models"][feature]) == 0,
        "created_by": username,
        "created_at": time.time()
    }
    
    model_data["default_models"][feature].append(new_model)
    save_model_management(model_data)
    log_activity(username, f"添加默认模型: {name} 到 {feature}")
    
    global MODEL_CHANGE_TIMESTAMP
    MODEL_CHANGE_TIMESTAMP = time.time()
    
    # 立即尝试加载模型
    load_success = False
    load_error = ""
    try:
        load_success, load_error = load_single_model(feature, path, arch=arch)
    except Exception as e:
        load_error = str(e)
        print(f"[WARNING] 添加模型时预加载失败 {path}: {e}")
    
    if load_success:
        message = "模型已添加并加载成功（所有用户都可以使用）"
    else:
        message = f"模型已记录，但加载失败：{load_error}。用户选择此模型时将无法使用，请检查文件路径和模型类型。"
    
    return JSONResponse({"ok": True, "model": new_model, "message": message, "load_success": load_success, "load_error": load_error})

# 管理员修改默认模型
@app.put("/api/admin/models/default/{model_id}")
async def update_default_model(model_id: str, request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})
    
    name = data.get("name")
    path = data.get("path")
    if not name or not path:
        return JSONResponse({"ok": False, "error": "参数不完整"})
    
    model_data = load_model_management()
    found = False
    
    for feature in model_data["default_models"]:
        for model in model_data["default_models"][feature]:
            if model["id"] == model_id:
                model["name"] = name
                model["path"] = path
                model["updated_by"] = username
                model["updated_at"] = time.time()
                found = True
                break
        if found:
            break
    
    if found:
        save_model_management(model_data)
        log_activity(username, f"修改默认模型: {model_id}")
        return JSONResponse({"ok": True, "message": "模型已更新"})
    return JSONResponse({"ok": False, "error": "模型不存在"})

# 浏览目录文件
@app.get("/api/admin/browse-files")
async def browse_files(request: Request, path: str = "."):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})
    
    try:
        # 安全检查，防止目录遍历
        path = os.path.abspath(path)
        base_dir = os.path.abspath(".")
        if not path.startswith(base_dir):
            path = base_dir
        
        files = []
        dirs = []
        if os.path.exists(path):
            for item in os.listdir(path):
                item_path = os.path.join(path, item)
                if os.path.isdir(item_path):
                    dirs.append({
                        "name": item,
                        "path": item_path,
                        "type": "directory"
                    })
                else:
                    # 只显示模型相关文件
                    ext = os.path.splitext(item)[1].lower()
                    if ext in ['.pth', '.pkl', '.pt', '.json', '.h5', '.hdf5']:
                        file_size = os.path.getsize(item_path)
                        files.append({
                            "name": item,
                            "path": item_path,
                            "size": file_size,
                            "type": "file"
                        })
        
        # 排序
        dirs.sort(key=lambda x: x["name"])
        files.sort(key=lambda x: x["name"])
        
        return JSONResponse({
            "ok": True, 
            "current_path": path,
            "parent_path": os.path.dirname(path) if path != base_dir else None,
            "directories": dirs,
            "files": files
        })
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})

# 管理员删除默认模型
@app.delete("/api/admin/models/default/{model_id}")
async def delete_default_model(model_id: str, request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})
    
    model_data = load_model_management()
    deleted = False
    deleted_name = ""
    deleted_feature = ""
    deleted_path = ""
    
    for feature in model_data["default_models"]:
        for i, model in enumerate(model_data["default_models"][feature]):
            if model["id"] == model_id:
                deleted_name = model["name"]
                deleted_feature = feature
                deleted_path = model["path"]
                model_data["default_models"][feature].pop(i)
                deleted = True
                # 如果删除的是默认模型，设置第一个为默认
                if model["is_default"] and len(model_data["default_models"][feature]) > 0:
                    model_data["default_models"][feature][0]["is_default"] = True
                break
        if deleted:
            break
    
    if deleted:
        save_model_management(model_data)
        log_activity(username, f"删除默认模型: {deleted_name}")
        
        global MODEL_CHANGE_TIMESTAMP
        MODEL_CHANGE_TIMESTAMP = time.time()
        
        # 从 all_models 缓存里也删除
        if deleted_feature in all_models and deleted_path in all_models[deleted_feature]:
            del all_models[deleted_feature][deleted_path]
            print(f"[INFO] 从缓存中删除模型: {deleted_path}")
        
        return JSONResponse({"ok": True, "message": "模型已删除"})
    return JSONResponse({"ok": False, "error": "模型不存在"})

# 管理员设置默认选中的模型
@app.put("/api/admin/models/default/{model_id}/set-default")
async def set_default_model(model_id: str, request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})
    
    model_data = load_model_management()
    found = False
    
    for feature in model_data["default_models"]:
        for model in model_data["default_models"][feature]:
            if model["id"] == model_id:
                # 清除同模块其他模型的默认标记
                for m in model_data["default_models"][feature]:
                    m["is_default"] = False
                model["is_default"] = True
                found = True
                break
        if found:
            break
    
    if found:
        save_model_management(model_data)
        log_activity(username, f"设置默认模型: {model_id}")
        return JSONResponse({"ok": True, "message": "已设置为默认模型"})
    return JSONResponse({"ok": False, "error": "模型不存在"})

# ==================== 统计分析 API ====================

# ==================== 统计分析 API ====================

# 获取详细统计数据
@app.get("/api/admin/stats/detailed")
async def get_detailed_stats(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username or users.get(username, {}).get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足"})
    
    from datetime import datetime, timedelta
    
    # 统计总用户
    total_users = len(users)
    admin_count = sum(1 for u in users.values() if u.get("role") == "admin")
    active_count = sum(1 for u in users.values() if u.get("status") == "active")
    banned_count = sum(1 for u in users.values() if u.get("status") == "banned")
    
    # 统计各功能使用情况
    feature_usage = {"feature1": 0, "feature2": 0, "feature3": 0, "feature4": 0}
    
    for uname, udata in users.items():
        for record in udata.get("usage_records", []):
            record_type = record.get("type", "")
            if "sand" in record_type or "feature1" in record_type:
                feature_usage["feature1"] += 1
            elif "cement" in record_type or "feature2" in record_type:
                feature_usage["feature2"] += 1
            elif "concrete" in record_type or "feature3" in record_type:
                feature_usage["feature3"] += 1
            elif "recommend" in record_type or "feature4" in record_type or "配比" in record_type:
                feature_usage["feature4"] += 1
    
    # ====== 活跃度计算 ======
    now = datetime.now()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=now.weekday())
    month_start = today_start - timedelta(days=29)
    
    # 从日志中提取用户操作记录
    user_ops = {u: {"day": [], "week": [], "month": []} for u in users}
    try:
        import json
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    op_user = entry.get("username", "")
                    ts_str = entry.get("timestamp", "")
                    action = entry.get("action", "")
                    if op_user not in user_ops:
                        continue
                    try:
                        op_time = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                    except:
                        continue
                    if op_time >= today_start:
                        user_ops[op_user]["day"].append((op_time, action))
                    if op_time >= week_start:
                        user_ops[op_user]["week"].append((op_time, action))
                    if op_time >= month_start:
                        user_ops[op_user]["month"].append((op_time, action))
                except:
                    pass
    except:
        pass
    
    def calc_score(ops_list):
        if not ops_list:
            return 0
        score = 0
        seen_dates = set()
        for op_time, action in ops_list:
            date_key = op_time.strftime("%Y-%m-%d")
            seen_dates.add(date_key)
            if action in ("login",):
                score += 1
            elif action in ("infer", "predict", "batch_infer", "upload"):
                score += 5
            elif action in ("download", "export"):
                score += 3
            elif action in ("chat", "ai_chat"):
                score += 2
            else:
                score += 1
        # 连续登录奖励
        active_days = len(seen_dates)
        if active_days >= 7:
            score *= 1.3
        elif active_days >= 4:
            score *= 1.15
        elif active_days >= 2:
            score *= 1.05
        return round(score, 1)
    
    def get_level(score, period):
        if period == "day":
            thresholds = [(12, "高活跃"), (5, "中活跃"), (1, "低活跃")]
        elif period == "week":
            thresholds = [(50, "高活跃"), (20, "中活跃"), (5, "低活跃")]
        else:
            thresholds = [(120, "高活跃"), (40, "中活跃"), (10, "低活跃")]
        for thresh, label in thresholds:
            if score >= thresh:
                return label
        return "不活跃"
    
    def get_level_style(level):
        styles = {
            "高活跃": ("#dcfce7", "#166534", "#22c55e"),
            "中活跃": ("#fef9c3", "#854d0e", "#eab308"),
            "低活跃": ("#ffedd5", "#9a3412", "#f97316"),
            "不活跃": ("#f1f5f9", "#475569", "#94a3b8"),
        }
        return styles.get(level, styles["不活跃"])
    
    user_activity = []
    for uname, udata in users.items():
        day_score = calc_score(user_ops[uname]["day"])
        week_score = calc_score(user_ops[uname]["week"])
        month_score = calc_score(user_ops[uname]["month"])
        day_level = get_level(day_score, "day")
        week_level = get_level(week_score, "week")
        month_level = get_level(month_score, "month")
        
        # 综合等级取最严格的（月为主参考）
        overall_level = month_level
        
        bg, text, dot = get_level_style(overall_level)
        
        user_activity.append({
            "username": uname,
            "user_code": udata.get("user_code", ""),
            "display_name": udata.get("display_name", uname),
            "nickname": udata.get("nickname", ""),
            "role": udata.get("role", "user"),
            "status": udata.get("status", "active"),
            "created_at": udata.get("created_at", 0),
            "usage_count": len(udata.get("usage_records", [])),
            "download_count": len(udata.get("download_records", [])),
            "day_score": day_score,
            "week_score": week_score,
            "month_score": month_score,
            "day_level": day_level,
            "week_level": week_level,
            "month_level": month_level,
            "overall_level": overall_level,
            "level_bg": bg,
            "level_text": text,
            "level_dot": dot,
        })
    
    user_activity.sort(key=lambda x: x["month_score"], reverse=True)
    
    # ====== 平台活跃度趋势（近14天） ======
    activity_trend = {"dates": [], "counts": []}
    for i in range(13, -1, -1):
        d = (today_start - timedelta(days=i)).strftime("%m-%d")
        day_start = today_start - timedelta(days=i)
        day_end = day_start + timedelta(days=1)
        count = 0
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        entry = json.loads(line)
                        ts_str = entry.get("timestamp", "")
                        if ts_str:
                            try:
                                t = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                                if day_start <= t < day_end:
                                    count += 1
                            except: pass
                    except: pass
        except: pass
        activity_trend["dates"].append(d)
        activity_trend["counts"].append(count)
    
    # ====== 各功能下载量统计 ======
    feature_downloads = {"feature1": 0, "feature2": 0, "feature3": 0, "feature4": 0}
    for uname, udata in users.items():
        for record in udata.get("download_records", []):
            rtype = record.get("type", "") or ""
            filename = record.get("filename", "") or ""
            if "sand" in rtype or "feature1" in rtype or "砂石" in filename:
                feature_downloads["feature1"] += 1
            elif "cement" in rtype or "feature2" in rtype or "水泥" in filename:
                feature_downloads["feature2"] += 1
            elif "concrete" in rtype or "feature3" in rtype or "混凝土" in filename:
                feature_downloads["feature3"] += 1
            elif "recommend" in rtype or "feature4" in rtype or "配比" in filename:
                feature_downloads["feature4"] += 1
    
    return JSONResponse({
        "ok": True,
        "overview": {
            "total_users": total_users,
            "admin_count": admin_count,
            "active_count": active_count,
            "banned_count": banned_count
        },
        "feature_usage": feature_usage,
        "feature_downloads": feature_downloads,
        "activity_trend": activity_trend,
        "user_activity": user_activity
    })


# ======================
# 生产批次管理API
# ======================

# 获取用户的生产批次
@app.get("/api/batches")
async def get_batches(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username:
        return JSONResponse({"ok": False, "error": "未登录"})
    
    user_data = users.get(username, {})
    batches = user_data.get("production_batches", [])
    return JSONResponse({"ok": True, "batches": batches})

# 创建新批次
@app.post("/api/batches")
async def create_batch(request: Request, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username:
        return JSONResponse({"ok": False, "error": "未登录"})
    
    user_data = users.get(username, {})
    if "production_batches" not in user_data:
        user_data["production_batches"] = []
    
    # 生成批次ID
    batch_id = f"batch_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    
    new_batch = {
        "id": batch_id,
        "project_name": data.get("project_name", ""),
        "location": data.get("location", ""),
        "pour_time": data.get("pour_time", ""),
        "status": "录入中",
        "raw_materials": data.get("raw_materials", {}),
        "process_test": data.get("process_test", {}),
        "prediction": {},
        "actual_test": {},
        "created_at": time.time()
    }
    
    user_data["production_batches"].append(new_batch)
    save_users_data()
    
    return JSONResponse({"ok": True, "batch": new_batch, "message": "批次创建成功"})

# 更新批次
@app.put("/api/batches/{batch_id}")
async def update_batch(request: Request, batch_id: str, data: dict = Body(...)):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username:
        return JSONResponse({"ok": False, "error": "未登录"})
    
    user_data = users.get(username, {})
    batches = user_data.get("production_batches", [])
    
    # 找到批次
    batch_idx = None
    for i, b in enumerate(batches):
        if b["id"] == batch_id:
            batch_idx = i
            break
    
    if batch_idx is None:
        return JSONResponse({"ok": False, "error": "批次不存在"})
    
    # 更新字段
    for key, value in data.items():
        if key == "status" and value:
            batches[batch_idx]["status"] = value
        elif key == "raw_materials" and value:
            batches[batch_idx]["raw_materials"] = value
        elif key == "process_test" and value:
            batches[batch_idx]["process_test"] = value
        elif key == "prediction" and value:
            batches[batch_idx]["prediction"] = value
        elif key == "actual_test" and value:
            batches[batch_idx]["actual_test"] = value
    
    save_users_data()
    
    return JSONResponse({"ok": True, "batch": batches[batch_idx], "message": "批次更新成功"})

# 删除批次
@app.delete("/api/batches/{batch_id}")
async def delete_batch(request: Request, batch_id: str):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    if not username:
        return JSONResponse({"ok": False, "error": "未登录"})
    
    user_data = users.get(username, {})
    batches = user_data.get("production_batches", [])
    
    batch_idx = None
    for i, b in enumerate(batches):
        if b["id"] == batch_id:
            batch_idx = i
            break
    
    if batch_idx is None:
        return JSONResponse({"ok": False, "error": "批次不存在"})
    
    del batches[batch_idx]
    save_users_data()
    
    return JSONResponse({"ok": True, "message": "删除成功"})

# ======================
# 原有预测接口
# ======================
@app.post("/api/{feature}/infer")
async def infer_api(
        request: Request,
        feature: str,
        file: UploadFile = File(...),
        model: str = Form("default"),
        frame_skip: str = Form("10")
):
    if feature not in FEATURES:
        return JSONResponse({"ok": False, "error": "未知功能模块"}, status_code=404)

    # 先获取用户
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)

    file_bytes = await file.read()
    
    try:
        skip = int(frame_skip) if frame_skip else FRAME_SKIP
    except:
        skip = FRAME_SKIP
    
    try:
        # 根据 model 参数选择对应的模型
        current_model = None
        if feature == "feature1":
            if model != "default":
                if model in all_models.get("feature1", {}):
                    current_model = all_models["feature1"][model]
                else:
                    # 尝试动态加载
                    norm_path = normalize_model_path(model)
                    arch = get_model_arch(model, "feature1")
                    loaded = load_sand_model(norm_path, arch=arch)
                    if loaded:
                        all_models.setdefault("feature1", {})[model] = loaded
                        current_model = loaded
                    else:
                        return {"ok": False, "error": f"所选模型加载失败，请确认文件路径 '{model}' 正确"}
            else:
                current_model = model_sand

            if current_model is None:
                return {"ok": False, "error": "砂石模型未加载"}
            
            image = Image.open(io.BytesIO(file_bytes)).convert('RGB')
            patches = split_cross_4(image)
            results = []
            patch_details = []
            for i, p in enumerate(patches):
                cls_idx, conf = predict_image_patch(current_model, p, transform)
                results.append((cls_idx, conf))
                patch_details.append({
                    "patch": i + 1,
                    "类别": CLASS_NAMES[cls_idx],
                    "置信度": round(float(conf), 4)
                })
            best_idx, best_conf = max(results, key=lambda x: x[1])
            final_label = CLASS_NAMES[best_idx]
            
            # 统计各类别置信度
            class_confidences = {}
            for cls_idx, conf in results:
                name = CLASS_NAMES[cls_idx]
                if name not in class_confidences:
                    class_confidences[name] = []
                class_confidences[name].append(round(float(conf), 4))
            
            if username:
                log_activity(username, "砂石识别", {"结果": final_label, "置信度": round(best_conf, 4)}, "sand")
            
            return {
                "ok": True, "功能": "砂石种类识别", 
                "预测类别": final_label, "置信度": round(best_conf, 4),
                "patch_details": patch_details,
                "class_confidences": class_confidences
            }

        elif feature == "feature2":
            print(f"\n{'='*80}")
            print(f"开始混凝土工作性能预测")
            print(f"{'='*80}")

            if model != "default":
                if model in all_models.get("feature2", {}):
                    current_model = all_models["feature2"][model]
                    print(f"  ✅ 使用用户选择的模型: {model}")
                else:
                    # 尝试动态加载
                    norm_path = normalize_model_path(model)
                    arch = get_model_arch(model, "feature2")
                    loaded = load_cement_model(norm_path, arch=arch)
                    if loaded:
                        all_models.setdefault("feature2", {})[model] = loaded
                        current_model = loaded
                        print(f"  ✅ 动态加载用户模型: {model}")
                    else:
                        return {"ok": False, "error": f"所选模型加载失败，请确认文件路径 '{model}' 正确"}
            else:
                current_model = model_cement
                print(f"  ✅ 使用默认模型")

            if current_model is None:
                return {"ok": False, "error": "水泥模型未加载"}
            
            temp_file = "temp_video.mp4"
            print(f"  📁 保存视频文件: {temp_file}, 大小: {len(file_bytes)} bytes")
            with open(temp_file, "wb") as f:
                f.write(file_bytes)
            
            cap = cv2.VideoCapture(temp_file)
            print(f"  🎬 打开视频: 成功={cap.isOpened()}")
            
            total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"  🎬 视频总帧数: {total_frames_video}")
            
            predictions = []
            frame_predictions = []
            frame_indices = []
            frame_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret: 
                    print(f"  📹 视频读取结束，共读取 {frame_count} 帧")
                    break
                
                if frame_count % skip == 0:
                    # 打印帧信息
                    if frame_count == 0:
                        print(f"  🖼️  处理第 0 帧 (跳过间隔={skip}):")
                        print(f"    帧形状: {frame.shape}")
                    
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(frame_rgb).convert("RGB")
                    
                    # 从MODELS_CONFIG里找到这个模型，看use_normalize字段
                    use_norm = True  # 默认
                    if model != "default":
                        # 在feature2里找
                        for model_info in MODELS_CONFIG.get("feature2", []):
                            if model_info["path"] == model:
                                use_norm = model_info.get("use_normalize", True)
                                break
                    
                    if use_norm:
                        tensor = transform(image).unsqueeze(0)
                        if frame_count == 0:
                            print(f"    🔧 使用 transform（含 Normalize）")
                    else:
                        tensor = cement_transform(image).unsqueeze(0)
                        if frame_count == 0:
                            print(f"    🔧 使用 cement_transform（无 Normalize）")
                    
                    # 预测
                    with torch.no_grad():
                        out = current_model(tensor).squeeze(0).numpy()
                    
                    predictions.append(out)
                    frame_predictions.append({
                        "frame": frame_count,
                        "Slump": round(float(out[0]), 4),
                        "Slump_flow": round(float(out[1]), 4),
                        "Cohesion": round(float(out[2]), 4),
                        "Aggregate_coating": round(float(out[3]), 4)
                    })
                    frame_indices.append(frame_count)
                    
                    # 打印前3帧的预测
                    if len(predictions) <= 3:
                        print(f"    帧 {frame_count} 预测: Slump={out[0]:.4f}, Flow={out[1]:.4f}, Cohesion={out[2]:.4f}, Aggregate={out[3]:.4f}")
                frame_count += 1
            
            cap.release()
            
            print(f"\n  📊 处理结果: 总帧数={frame_count}, 预测帧数={len(predictions)}")
            
            if len(predictions) > 0:
                avg = np.mean(predictions, axis=0)
                print(f"  📊 平均预测: Slump={avg[0]:.4f}, Flow={avg[1]:.4f}, Cohesion={avg[2]:.4f}, Aggregate={avg[3]:.4f}")
            else:
                print(f"  ❌ 没有预测到任何帧!")
                avg = np.zeros(4)
            
            if username:
                log_activity(username, "混凝土工作性能预测", {
                    "Slump": round(float(avg[0]), 4),
                    "Slump_flow": round(float(avg[1]), 4),
                    "Cohesion": round(float(avg[2]), 4),
                    "Aggregate_coating": round(float(avg[3]), 4)
                }, "cement")
            
            return {
                "ok": True, "功能": "混凝土工作性能预测",
                "Slump": round(float(avg[0]), 4),
                "Slump_flow": round(float(avg[1]), 4),
                "Cohesion": round(float(avg[2]), 4),
                "Aggregate_coating": round(float(avg[3]), 4),
                "frame_predictions": frame_predictions,
                "total_frames": frame_count,
                "used_frame_skip": skip
            }

        elif feature == "feature3":
            return {"ok": True, "功能": "混凝土强度预测", "提示": "请使用前端表单或Excel上传"}

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        return {"ok": False, "error": "预测失败", "原因": str(e), "detail": error_detail}


def predict_image_patch(model, image_pil, transform):
    tensor = transform(image_pil).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
        prob = torch.nn.functional.softmax(out, dim=1)[0]
        conf, cls_idx = torch.max(prob, dim=0)
    return cls_idx.item(), conf.item()


def split_cross_4(image: Image.Image):
    w, h = image.size
    cx, cy = w // 2, h // 2
    return [
        image.crop((0, 0, cx, cy)),
        image.crop((cx, 0, w, cy)),
        image.crop((0, cy, cx, h)),
        image.crop((cx, cy, w, h)),
    ]

# ======================================
# 智能体系统
# ======================================
from agent_system import (
    create_agent_system, DispatcherAgent,
    log_agent_activity
)

agent_dispatcher: DispatcherAgent = None


def init_agent_system():
    global agent_dispatcher
    agent_dispatcher = create_agent_system()
    print(f"[Agent] 智能体系统已初始化，注册智能体: {list(agent_dispatcher.agents.keys())}")


# 智能体API - 获取所有智能体状态
@app.get("/api/agents/status")
async def get_agents_status():
    if not agent_dispatcher:
        return {"ok": False, "error": "智能体系统未初始化"}
    return {
        "ok": True,
        "agents": agent_dispatcher.get_all_agents_info()
    }


# 智能体API - 智能调度
@app.post("/api/agents/dispatch")
async def dispatch_agent(data: dict = Body(...)):
    if not agent_dispatcher:
        return {"ok": False, "error": "智能体系统未初始化"}

    user_message = data.get("message", "")
    context = data.get("context", {})

    log_agent_activity("调度智能体", "dispatch", {"message": user_message})

    result = await agent_dispatcher.dispatch(user_message, context)
    return result


# 智能体API - 智能对话（增强版AI助手）
@app.post("/api/agents/chat")
async def agent_chat(data: dict = Body(...)):
    if not agent_dispatcher:
        return {"ok": False, "error": "智能体系统未初始化"}

    user_message = data.get("message", "")
    session_id = data.get("session_id", "")
    username = active_sessions.get(session_id) if session_id else None

    log_agent_activity("调度智能体", "chat", {"username": username, "message": user_message})

    dispatch_result = await agent_dispatcher.dispatch(user_message)

    context_info = ""
    matched_agents = dispatch_result.get("intent", {}).get("matched_agents", [])
    tool_results = {}

    # 预测专家：分析强度趋势
    if "预测专家" in matched_agents:
        recent_concrete = []
        for uname, udata in users.items():
            for r in udata.get("usage_records", [])[:30]:
                if r.get("type") == "concrete":
                    recent_concrete.append(r)
        if recent_concrete:
            context_info += "\n[强度趋势分析] 检测到最近的混凝土预测数据"
        else:
            context_info += "\n[强度趋势分析] 暂无混凝土强度预测数据，请先进行强度预测"

    # 配比专家：直接调用配比推荐逻辑
    if "配比专家" in matched_agents:
        import re
        target_match = re.search(r'(\d+)\s*MPa|目标强度\s*(\d+)|强度\s*(\d+)', user_message)
        target_strength = 0
        if target_match:
            target_strength = int(target_match.group(1) or target_match.group(2) or target_match.group(3))

        if target_strength > 0 and recommend_model is not None:
            try:
                MATERIAL_PRICES = {
                    "水泥": 450, "水": 2, "粉煤灰": 280,
                    "矿渣": 320, "细骨料": 80, "粗骨料": 75, "减水剂": 5500
                }
                MATERIAL_RANGES = {
                    "水泥": (280, 540), "水": (150, 228),
                    "粉煤灰": (0, 150), "矿渣": (0, 180),
                    "细骨料": (590, 830), "粗骨料": (930, 1100), "减水剂": (0, 10)
                }
                ENVIRONMENTAL_WEIGHTS = {"水泥": -1.0, "粉煤灰": 0.6, "矿渣": 0.5}
                FEATURE_COLS = ["水泥", "矿渣", "粉煤灰", "水", "减水剂", "粗骨料", "细骨料"]

                import random
                from xgboost import DMatrix

                candidate_ratios = []
                target_low = target_strength * 1.15
                target_high = target_strength * 1.30

                for _ in range(5000):
                    ratio = {}
                    for col in FEATURE_COLS:
                        min_v, max_v = MATERIAL_RANGES[col]
                        ratio[col] = round(random.uniform(min_v, max_v), 1)

                    total_binder = ratio["水泥"] + ratio["矿渣"] + ratio["粉煤灰"]
                    water_binder_ratio = ratio["水"] / total_binder if total_binder > 0 else 1.0

                    if water_binder_ratio < 0.3 or water_binder_ratio > 0.7:
                        continue

                    df_pred = pd.DataFrame([ratio])
                    dmat = DMatrix(df_pred)
                    pred = float(recommend_model.predict(dmat)[0])

                    if target_low <= pred <= target_high:
                        cost = sum(ratio[col] / 1000 * MATERIAL_PRICES[col] for col in FEATURE_COLS)
                        cost = round(cost, 2)
                        env_score = sum(ratio[mat] * weight for mat, weight in ENVIRONMENTAL_WEIGHTS.items())
                        env_score = env_score / total_binder if total_binder > 0 else 0
                        score = cost * 0.7 - env_score * 50
                        candidate_ratios.append({
                            "ratio": ratio.copy(), "strength": round(pred, 1),
                            "cost": cost, "score": score,
                            "water_binder_ratio": round(water_binder_ratio, 3),
                            "cement_ratio": round(ratio["水泥"] / total_binder * 100, 1) if total_binder > 0 else 100
                        })

                if candidate_ratios:
                    candidate_ratios.sort(key=lambda x: x["score"])
                    best = candidate_ratios[0]
                    best_ratio = best["ratio"]

                    tool_results["recommend"] = {
                        "ok": True,
                        "target_strength": target_strength,
                        "best_plan": {
                            "预测抗压强度(MPa)": best["strength"],
                            "材料成本": best["cost"],
                            "水胶比": best["water_binder_ratio"],
                            "配合比": {
                                "水泥": best_ratio["水泥"],
                                "矿渣": best_ratio["矿渣"],
                                "粉煤灰": best_ratio["粉煤灰"],
                                "水": best_ratio["水"],
                                "减水剂": best_ratio["减水剂"],
                                "粗骨料": best_ratio["粗骨料"],
                                "细骨料": best_ratio["细骨料"]
                            }
                        },
                        "alternatives_count": min(3, len(candidate_ratios) - 1)
                    }

                    context_info += f"\n[配比推荐结果] 目标强度 {target_strength} MPa"
                    context_info += f"\n最优方案：预测强度 {best['strength']} MPa，成本 {best['cost']} 元/m³"
                    context_info += f"\n配合比：水泥 {best_ratio['水泥']}、矿渣 {best_ratio['矿渣']}、粉煤灰 {best_ratio['粉煤灰']}、水 {best_ratio['水']}、减水剂 {best_ratio['减水剂']}、粗骨料 {best_ratio['粗骨料']}、细骨料 {best_ratio['细骨料']} (kg/m³)"
                    context_info += f"\n水胶比：{best['water_binder_ratio']}"
                    if len(candidate_ratios) > 1:
                        context_info += f"\n另有 {min(3, len(candidate_ratios)-1)} 个备选方案"
                else:
                    tool_results["recommend"] = {"ok": False, "error": "未找到合规方案"}
                    context_info += f"\n[配比推荐] 目标强度 {target_strength} MPa，未找到合规配比方案。建议调整目标强度（如35MPa或45MPa）"
            except Exception as e:
                import traceback
                traceback.print_exc()
                context_info += f"\n[配比推荐] 调用异常: {str(e)}"
        elif target_strength > 0:
            tool_results["recommend"] = {"ok": False, "error": "推荐模型未加载"}
            context_info += f"\n[配比推荐] 目标强度 {target_strength} MPa，但推荐模型未加载。请前往「模型管理」页面，为配比推荐加载模型文件（concrete_xgb_v1.json），加载后再试"
        else:
            context_info += "\n[配比专家] 请提供目标强度，例如：'推荐配比，目标强度40MPa'"

    # 识别专家
    if "识别专家" in matched_agents:
        context_info += "\n[识别专家] 请在砂石识别页面上传图片进行识别，或描述您的识别需求"

    # 报告生成器
    if "报告生成器" in matched_agents:
        context_info += "\n[报告生成器] 已生成分析报告摘要"

    enhanced_message = user_message
    if context_info:
        enhanced_message += f"\n\n[系统实时数据]{context_info}"

    return {
        "ok": True,
        "dispatch": dispatch_result,
        "enhanced_message": enhanced_message,
        "context_info": context_info,
        "agents_involved": matched_agents,
        "tool_results": tool_results
    }


# 重新加载数据（管理员功能，用于导入测试数据后刷新）
@app.post("/api/admin/reload-data")
async def reload_data(request: Request):
    """重新从文件加载用户数据到内存"""
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)

    if not username:
        return JSONResponse({"ok": False, "error": "未登录"})

    user_data = users.get(username, {})
    if user_data.get("role") != "admin":
        return JSONResponse({"ok": False, "error": "权限不足，仅管理员可执行此操作"})

    try:
        load_users_data()
        return JSONResponse({
            "ok": True,
            "message": "数据重载成功",
            "user_count": len(users),
            "batches_count": sum(len(u.get("production_batches", [])) for u in users.values())
        })
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"重载数据失败: {str(e)}"})


# 服务器启动时加载数据
@app.on_event("startup")
async def startup_event():
    load_users_data()
    load_model_config()
    load_sessions_data()
    init_model_management()
    init_agent_system()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)