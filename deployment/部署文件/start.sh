
#!/bin/bash

echo "======================================"
echo "砂石智能识别与检测系统 - 启动脚本"
echo "======================================"
echo ""

cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "虚拟环境不存在，正在创建..."
    python3 -m venv venv
    echo "虚拟环境创建完成！"
fi

echo "正在激活虚拟环境..."
source venv/bin/activate

echo "正在检查依赖..."
pip install -r requirements.txt -q

echo ""
echo "======================================"
echo "正在启动服务..."
echo "服务地址: http://localhost:8000"
echo "按 Ctrl+C 停止服务"
echo "======================================"
echo ""

uvicorn app:app --host 0.0.0.0 --port 8000 --reload
