# 砂石智能识别与检测系统

基于深度学习的混凝土质量智能分析软件，集成了砂石识别、水泥质量检测、混凝土强度预测等核心功能。

## 功能特点

- 🏗️ **砂石种类识别**：支持图片和视频识别，可识别7种砂石类型
- 🧱 **水泥指标预测**：基于图像的水泥质量评估，预测坍落度等4项指标
- 🏢 **混凝土强度预测**：预测28天抗压强度，智能配比推荐
- 👥 **用户权限管理**：完整的用户认证和权限控制
- 📊 **操作日志记录**：所有操作可追溯
- 🤖 **AI 助手集成**：集成 Nemotron 3 Super (120B) 模型，提供智能问答服务

## 🚀 快速开始

### 基础启动

1. 双击运行 `一键启动.bat`
2. 等待自动配置完成
3. 浏览器访问 http://127.0.0.1:8000
4. 使用默认账号登录：admin / admin123

### 配置 AI 助手（Nemotron 3 Super）

系统已集成 **NVIDIA Nemotron 3 Super (120B)** 模型，通过 OpenRouter 平台提供服务。

#### 配置步骤：

1. **获取 API Key**：
   - 访问 https://openrouter.ai/keys
   - 注册/登录账号
   - 创建免费 API Key（每天 50 次免费调用）

2. **在系统中配置**：
   - 登录系统，进入管理员后台
   - 进入 AI 模型管理
   - 选择 "Nemotron 3 Super"
   - 填入你的 OpenRouter API Key
   - 保存配置

3. **重启系统**：
   - 保存配置后重启系统才能生效

4. **开始使用**：
   - 点击界面中的 "AI 助手" 按钮
   - 选择 "Nemotron 3 Super" 模型
   - 开始对话！

详细使用说明请查看：[Nemotron 使用指南](NEMOTRON_GUIDE.md)

## 系统要求

- Windows 7/10/11
- Python 3.8+
- 4GB+ 内存

## 项目结构

```
app/
├── main.py                    # 主程序
├── requirements.txt           # 依赖列表
├── ai_api_config.json        # AI API 配置
├── AI_GUIDE.md              # API 使用指南
├── NEMOTRON_GUIDE.md        # Nemotron 使用指南
├── 模型存放/                # AI模型文件
├── templates/                # 网页模板
└── static/                   # 静态资源
```

## 默认账号

- 用户名：admin
- 密码：admin123

## 📚 更多文档

- [API 使用指南](app/API_GUIDE.md) - API 接口文档
- [Nemotron 使用指南](NEMOTRON_GUIDE.md) - NVIDIA Nemotron 详细使用说明
- [技术架构文档](app/技术架构文档.md) - 系统技术架构说明

## 🔌 API 优先设计

系统采用 API 优先设计，所有功能可通过 RESTful API 调用：

- 访问 `/docs` 查看交互式 API 文档
- 访问 `/api/health` 检查系统健康状态
- 访问 `/api/info` 查看系统信息

详细 API 使用说明请查看 [API 使用指南](app/API_GUIDE.md)

## 🤖 已集成的 AI 模型

| 模型 | 说明 |
|------|-----|
| Nemotron 4 (340B) | NVIDIA 最新开发的大型语言模型，通过 OpenRouter 提供，每天 50 次免费调用 |
| Nemotron 3 (8B) | NVIDIA 轻量化模型，适合快速响应 |
| Deepseek | 备用 API 模型 |
| 本地知识库 | 离线模式，基于预定义知识库 |
