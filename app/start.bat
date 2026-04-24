@echo off
echo 正在启动服务器...
start http://127.0.0.1:8000
echo.
echo 服务器地址：http://127.0.0.1:8000
echo 按 Ctrl+C 停止服务器
echo.
uvicorn main:app --reload --host 127.0.0.1 --port 8000
pause
