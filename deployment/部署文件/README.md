
# 砂石智能识别与检测系统 - 部署文档

## 📋 项目简介

本项目是一个基于深度学习的混凝土质量智能分析系统，提供以下核心功能：
- **砂石种类识别**：识别砂石图像，分类为7种不同类型
- **水泥指标预测**：分析水泥搅拌视频，预测4项关键指标
- **混凝土强度预测**：根据配合比参数预测混凝土强度
- **混凝土配比推荐**：根据目标强度智能推荐最优配合比

## 📁 项目结构

```
app/
├── app.py                 # 后端主程序 (FastAPI)
├── requirements.txt       # Python依赖清单
├── utils.py               # 数据处理和预测函数
├── model/                 # 训练好的模型文件
│   ├── trained_mobilenetv2.pth          # 砂石识别模型
│   ├── cement_model_gpu.pth             # 水泥指标预测模型
│   ├── 混凝土强度预测模型_XGBoost.pkl   # 混凝土强度预测模型
│   ├── concrete_xgb_v1.json             # 混凝土配比推荐模型
│   └── 标准化器.pkl                     # 数据标准化器
├── api/                  # API接口逻辑 (可选)
├── static/               # 静态资源文件
├── templates/            # HTML模板文件
└── start.sh              # 启动脚本 (Linux/Mac)
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.8+
- pip 包管理器
- 建议使用虚拟环境

### 2. 安装依赖

```bash
# 创建虚拟环境 (推荐)
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 启动服务

#### 方式一：直接运行 (Windows/Linux)
```bash
python app.py
```

#### 方式二：使用uvicorn
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

#### 方式三：使用启动脚本 (Linux/Mac)
```bash
chmod +x start.sh
./start.sh
```

### 4. 访问服务

服务启动后，在浏览器中访问：
- 主页: http://localhost:8000
- 健康检查: http://localhost:8000/health

## 🔧 配置说明

### 默认账号

- 用户名: `admin`
- 密码: `admin123`

### 端口配置

默认端口为 `8000`，如需修改，编辑 `app.py` 最后一行：

```python
uvicorn.run(app, host="0.0.0.0", port=8000)  # 修改 port 参数
```

### 模型路径配置

模型文件默认存放于 `model/` 目录，如需修改，编辑 `app.py` 中的 `MODEL_DIR` 变量：

```python
MODEL_DIR = "model"  # 修改为你的模型路径
```

## 📡 API接口文档

### 认证接口

#### 登录
```http
POST /api/login
Content-Type: application/json

{
  "username": "admin",
  "password": "admin123"
}
```

### 砂石识别接口

#### 单张图片识别
```http
POST /api/feature1/infer
Content-Type: multipart/form-data

file: [图片文件]
```

**响应示例:**
```json
{
  "ok": true,
  "result": {
    "class": "机制砂",
    "confidence": 0.95,
    "all_probabilities": {
      "10-16": 0.01,
      "10-20": 0.01,
      "20-30": 0.01,
      "5-10": 0.01,
      "其他": 0.01,
      "机制砂": 0.95,
      "石屑": 0.01
    }
  }
}
```

### 水泥指标预测接口

#### 视频预测
```http
POST /api/feature2/infer
Content-Type: multipart/form-data

file: [视频文件]
```

**响应示例:**
```json
{
  "ok": true,
  "result": {
    "Slump": 180.5,
    "Slump_flow": 450.2,
    "Cohesion": 0.85,
    "Aggregate_coating": 0.92
  }
}
```

### 混凝土强度预测接口

#### 单条预测
```http
POST /api/feature3/predict
Content-Type: application/json

{
  "水泥": 350,
  "矿渣": 80,
  "粉煤灰": 60,
  "水": 185,
  "减水剂": 5.5,
  "粗骨料": 1050,
  "细骨料": 720
}
```

**响应示例:**
```json
{
  "ok": true,
  "result": {
    "strength": 38.5
  }
}
```

### 混凝土配比推荐接口

#### 配比推荐
```http
POST /api/feature3/recommend
Content-Type: application/json

{
  "target_strength": 35,
  "prices": {
    "水泥": 450,
    "水": 2,
    "粉煤灰": 280,
    "矿渣": 320,
    "细骨料": 80,
    "粗骨料": 75,
    "减水剂": 5500
  }
}
```

**响应示例:**
```json
{
  "ok": true,
  "result": {
    "target_strength": 35,
    "recommended_ratio": {
      "水泥": 320.5,
      "矿渣": 95.0,
      "粉煤灰": 70.0,
      "水": 178.0,
      "减水剂": 4.8,
      "粗骨料": 1020.0,
      "细骨料": 705.0
    },
    "predicted_strength": 39.2,
    "cost": 45.8,
    "water_binder_ratio": 0.42
  }
}
```

## 🔍 健康检查

访问 `/health` 端点可以检查服务状态和模型加载情况：

```http
GET /health
```

**响应示例:**
```json
{
  "status": "ok",
  "models": {
    "sand": true,
    "cement": true,
    "concrete_strength": true,
    "concrete_recommend": true
  }
}
```

## 📊 模型说明

### 砂石识别模型
- 架构: MobileNetV2 / ShuffleNetV2
- 输入: 224x224 RGB图像
- 输出: 7个类别概率
- 类别: 10-16, 10-20, 20-30, 5-10, 其他, 机制砂, 石屑

### 水泥指标预测模型
- 架构: ResNet18 / ResNet34 / EfficientNet-B0
- 输入: 224x224 RGB图像
- 输出: 4个连续值 (Slump, Slump_flow, Cohesion, Aggregate_coating)

### 混凝土强度预测模型
- 算法: XGBoost
- 输入: 7个配合比参数
- 输出: 混凝土强度 (MPa)

### 混凝土配比推荐模型
- 算法: XGBoost + 多目标优化
- 输入: 目标强度、材料价格
- 输出: 最优配合比

## 🛠️ 常见问题

### Q: 模型加载失败怎么办？
A: 检查 `model/` 目录下是否存在所有必需的模型文件，确认文件路径正确。

### Q: 如何更换模型？
A: 将新的模型文件放入 `model/` 目录，并在 `app.py` 的 `load_models()` 函数中更新文件名。

### Q: 服务启动后无法访问？
A: 检查防火墙设置，确保8000端口开放，或修改为其他端口。

### Q: 如何在生产环境部署？
A: 建议使用Gunicorn + Nginx部署，参考下方的生产环境部署指南。

## 🏭 生产环境部署

### 使用Gunicorn (Linux)

1. 安装Gunicorn:
```bash
pip install gunicorn
```

2. 启动服务:
```bash
gunicorn -w 4 -k uvicorn.workers.UvicornWorker app:app --bind 0.0.0.0:8000
```

### 使用Docker (推荐)

创建 `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

构建和运行:
```bash
docker build -t sand-detection .
docker run -p 8000:8000 sand-detection
```

## 📞 技术支持

如有问题，请查看：
- 代码注释
- 日志输出
- 联系开发团队

## 📄 许可证

本项目仅供学习和研究使用。

---

**最后更新**: 2026-04-28
