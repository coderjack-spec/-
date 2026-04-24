from fastapi import FastAPI, Request, Body
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import os
import time

# 创建FastAPI应用
app = FastAPI(title="用户认证系统")

# 静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

# 模板配置
templates = Jinja2Templates(directory="templates")

# 模拟用户数据存储
users = {}

# 模拟会话存储
active_sessions = {}

# 首页
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# 登录页面
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})

# 注册页面
@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})

# 登录API
@app.post("/api/login")
async def login(data: dict = Body(...)):
    username = data.get("username")
    password = data.get("password")
    
    if not username or not password:
        return {"ok": False, "error": "请填写用户名和密码"}
    
    # 检查用户是否存在
    if username not in users:
        return {"ok": False, "error": "用户名或密码错误"}
    
    # 检查密码是否正确
    if users[username] != password:
        return {"ok": False, "error": "用户名或密码错误"}
    
    # 生成会话ID
    session_id = f"session_{int(time.time())}_{username}"
    active_sessions[session_id] = username
    
    return {"ok": True, "session_id": session_id, "username": username}

# 注册API
@app.post("/api/register")
async def register(data: dict = Body(...)):
    username = data.get("username")
    password = data.get("password")
    
    if not username or not password:
        return {"ok": False, "error": "请填写用户名和密码"}
    
    # 检查用户名是否已存在
    if username in users:
        return {"ok": False, "error": "用户名已存在"}
    
    # 保存用户信息
    users[username] = password
    return {"ok": True, "message": "注册成功"}

# 登出API
@app.post("/api/logout")
async def logout():
    return {"ok": True, "message": "登出成功"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)