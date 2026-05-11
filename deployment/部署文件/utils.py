
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import pandas as pd
import joblib
import os
from xgboost import Booster, DMatrix
import random

CLASS_NAMES = ["10-16", "10-20", "20-30", "5-10", "其他", "机制砂", "石屑"]
CEMENT_LABELS = ["Slump", "Slump_flow", "Cohesion", "Aggregate_coating"]
FRAME_SKIP = 10

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

cement_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def load_sand_model(model_path):
    try:
        state_dict = torch.load(model_path, map_location="cpu")
        cleaned_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_key = k.replace("model.", "")
            elif k.startswith("backbone."):
                new_key = k.replace("backbone.", "")
            else:
                new_key = k
            cleaned_dict[new_key] = v
        
        use_shufflenet = any(
            k.startswith("stage2.") or k.startswith("stage3.") or k.startswith("stage4.")
            for k in cleaned_dict
        )
        
        if use_shufflenet:
            model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
            model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        else:
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            for idx, param in enumerate(model.parameters()):
                param.requires_grad = (idx >= 40)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_NAMES))
        
        try:
            model.load_state_dict(cleaned_dict, strict=True)
        except:
            model.load_state_dict(cleaned_dict, strict=False)
        
        model.eval()
        return model
    except Exception as e:
        print(f"砂石模型加载失败: {e}")
        return None

def load_cement_model(model_path):
    try:
        state_dict = torch.load(model_path, map_location="cpu")
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_key = k.replace("model.", "")
            elif k.startswith("resnet."):
                new_key = k.replace("resnet.", "")
            else:
                new_key = k
            new_state_dict[new_key] = v
        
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
        
        if is_efficientnet:
            import timm
            model = timm.create_model('efficientnet_b0', pretrained=False)
            model.classifier = nn.Linear(model.classifier.in_features, 4)
        elif is_resnet34:
            model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            model.fc = nn.Linear(model.fc.in_features, 4)
        else:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            model.fc = nn.Linear(model.fc.in_features, 4)
        
        try:
            model.load_state_dict(new_state_dict, strict=True)
        except:
            model.load_state_dict(new_state_dict, strict=False)
        
        model.eval()
        return model
    except Exception as e:
        print(f"水泥模型加载失败: {e}")
        return None

def load_concrete_strength_model(model_path):
    try:
        model = joblib.load(model_path)
        scaler_path = os.path.join(os.path.dirname(model_path), "标准化器.pkl")
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
        else:
            scaler = None
        return model, scaler
    except Exception as e:
        print(f"混凝土强度模型加载失败: {e}")
        return None, None

def load_concrete_recommend_model(model_path):
    try:
        model = Booster()
        model.load_model(model_path)
        return model
    except Exception as e:
        print(f"混凝土配比模型加载失败: {e}")
        return None

def predict_sand(model, image):
    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        probabilities = torch.softmax(outputs, dim=1)
        confidence = probabilities[0][predicted[0]].item()
    
    return {
        "class": CLASS_NAMES[predicted[0]],
        "confidence": float(confidence),
        "all_probabilities": {CLASS_NAMES[i]: float(probabilities[0][i]) for i in range(len(CLASS_NAMES))}
    }

def predict_cement(model, video_path):
    cap = cv2.VideoCapture(video_path)
    predictions = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % FRAME_SKIP == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)
            img_tensor = cement_transform(pil_image).unsqueeze(0)
            
            with torch.no_grad():
                output = model(img_tensor)
                if output.dim() == 1:
                    output = output.unsqueeze(0)
                predictions.append(output.cpu().numpy()[0])
        
        frame_count += 1
    
    cap.release()
    
    if not predictions:
        return None
    
    avg_prediction = np.mean(predictions, axis=0)
    result = {CEMENT_LABELS[i]: float(avg_prediction[i]) for i in range(len(CEMENT_LABELS))}
    
    return result

def predict_concrete_strength(model, scaler, data):
    try:
        feature_cols = ["水泥", "矿渣", "粉煤灰", "水", "减水剂", "粗骨料", "细骨料"]
        input_data = []
        
        for col in feature_cols:
            if col in data:
                input_data.append(float(data[col]))
            else:
                input_data.append(0.0)
        
        df = pd.DataFrame([input_data], columns=feature_cols)
        
        if scaler:
            df_scaled = scaler.transform(df)
            prediction = model.predict(df_scaled)[0]
        else:
            prediction = model.predict(df)[0]
        
        return {"strength": float(prediction)}
    except Exception as e:
        raise Exception(f"预测失败: {e}")

def recommend_concrete_ratio(model, data):
    try:
        target_strength = float(data.get("target_strength", 30))
        
        material_prices = {
            "水泥": data.get("prices", {}).get("水泥", 450),
            "水": data.get("prices", {}).get("水", 2),
            "粉煤灰": data.get("prices", {}).get("粉煤灰", 280),
            "矿渣": data.get("prices", {}).get("矿渣", 320),
            "细骨料": data.get("prices", {}).get("细骨料", 80),
            "粗骨料": data.get("prices", {}).get("粗骨料", 75),
            "减水剂": data.get("prices", {}).get("减水剂", 5500)
        }
        
        material_ranges = {
            "水泥": (280, 540),
            "水": (150, 228),
            "粉煤灰": (0, 150),
            "矿渣": (0, 180),
            "细骨料": (590, 830),
            "粗骨料": (930, 1100),
            "减水剂": (0, 10)
        }
        
        feature_cols = ["水泥", "矿渣", "粉煤灰", "水", "减水剂", "粗骨料", "细骨料"]
        candidate_ratios = []
        target_low = target_strength * 1.15
        target_high = target_strength * 1.30
        
        for _ in range(5000):
            ratio = {}
            for col in feature_cols:
                min_v, max_v = material_ranges[col]
                ratio[col] = round(random.uniform(min_v, max_v), 1)
            
            total_binder = ratio["水泥"] + ratio["矿渣"] + ratio["粉煤灰"]
            water_binder_ratio = ratio["水"] / total_binder if total_binder > 0 else 1.0
            
            if water_binder_ratio < 0.3 or water_binder_ratio > 0.7:
                continue
            
            df_pred = pd.DataFrame([[ratio[col] for col in feature_cols]], columns=feature_cols)
            dmat = DMatrix(df_pred)
            pred = float(model.predict(dmat)[0])
            
            if target_low <= pred <= target_high:
                cost = sum(ratio[col] / 1000 * material_prices[col] for col in feature_cols)
                cost = round(cost, 2)
                
                env_score = (-ratio["水泥"] + ratio["粉煤灰"] * 0.6 + ratio["矿渣"] * 0.5) / total_binder if total_binder > 0 else 0
                score = cost * 0.7 - env_score * 50
                
                candidate_ratios.append({
                    "ratio": ratio,
                    "strength": round(pred, 1),
                    "cost": cost,
                    "score": score,
                    "water_binder_ratio": round(water_binder_ratio, 3)
                })
        
        if not candidate_ratios:
            raise Exception("未找到合适的配比方案")
        
        candidate_ratios.sort(key=lambda x: x["score"])
        best = candidate_ratios[0]
        
        return {
            "target_strength": target_strength,
            "recommended_ratio": {
                "水泥": best["ratio"]["水泥"],
                "矿渣": best["ratio"]["矿渣"],
                "粉煤灰": best["ratio"]["粉煤灰"],
                "水": best["ratio"]["水"],
                "减水剂": best["ratio"]["减水剂"],
                "粗骨料": best["ratio"]["粗骨料"],
                "细骨料": best["ratio"]["细骨料"]
            },
            "predicted_strength": best["strength"],
            "cost": best["cost"],
            "water_binder_ratio": best["water_binder_ratio"]
        }
    except Exception as e:
        raise Exception(f"配比推荐失败: {e}")
