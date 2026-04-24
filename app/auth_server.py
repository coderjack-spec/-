from fastapi import FastAPI, Request, Body
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import time
import json
from datetime import datetime

# 创建FastAPI应用
app = FastAPI(title="用户认证系统")

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有方法
    allow_headers=["*"],  # 允许所有头部
)

# 静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

# 模板配置
templates = Jinja2Templates(directory="templates")

# 模拟用户数据存储
users = {
    "admin": {"password": "admin123", "role": "admin", "created_at": time.time(), "status": "active"}
}

# 模拟会话存储
active_sessions = {}

# 日志文件
LOG_FILE = "user_activity.log"

# 权限配置
PERMISSIONS = {
    "admin": ["view_users", "manage_users", "view_logs", "manage_files", "view_stats"],
    "user": ["use_features", "download_results"]
}

# 记录日志
def log_activity(username, action, details=None):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": timestamp,
        "username": username,
        "action": action,
        "details": details
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

# 首页
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    return templates.TemplateResponse("index.html", {"request": request, "username": username})

# 登录页面
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})

# 注册页面
@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request})

# 用户协议页面
@app.get("/agreement", response_class=HTMLResponse)
def agreement_page(request: Request):
    return templates.TemplateResponse("agreement.html", {"request": request})

# 测试API
@app.get("/api/test")
async def test():
    return {"ok": True, "users": users, "active_sessions": active_sessions}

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
    
    # 检查用户状态
    if users[username].get("status") == "banned":
        return {"ok": False, "error": "账号已被封禁"}
    
    # 检查密码是否正确
    if users[username]["password"] != password:
        return {"ok": False, "error": "用户名或密码错误"}
    
    # 生成会话ID
    session_id = f"session_{int(time.time())}_{username}"
    active_sessions[session_id] = username
    
    return {"ok": True, "session_id": session_id, "username": username, "role": users[username].get("role", "user")}

# 获取用户列表API
@app.get("/api/users/list")
async def get_users_list():
    return {"ok": True, "users": list(users.keys()), "user_details": users}

# 测试API
@app.get("/api/test")
async def test():
    return {"ok": True, "message": "测试成功", "users": users, "admin_password": users.get("admin", {}).get("password")}

# 注册API
@app.post("/api/register")
async def register(data: dict = Body(...)):
    username = data.get("username")
    password = data.get("password")
    
    if not username or not password:
        return {"ok": False, "error": "请填写用户名和密码"}
    
    # 检查用户名是否已存在
    if username in users:
        # 记录注册失败
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "username": username, "action": "register_failed", "details": {"reason": "用户名已存在"}}, ensure_ascii=False) + "\n")
        except:
            pass
        return {"ok": False, "error": "用户名已存在"}
    
    # 保存用户信息
    users[username] = {
        "password": password,
        "role": "user",
        "created_at": time.time(),
        "status": "active",
        "permissions": PERMISSIONS["user"]
    }
    
    # 记录注册成功
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "username": username, "action": "register", "details": {"ip": "127.0.0.1"}}, ensure_ascii=False) + "\n")
    except:
        pass
    
    return {"ok": True, "message": "注册成功"}

# 登出API
@app.post("/api/logout")
async def logout(request: Request):
    session_id = request.cookies.get("session_id")
    if session_id and session_id in active_sessions:
        username = active_sessions[session_id]
        # 记录登出
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "username": username, "action": "logout", "details": None}, ensure_ascii=False) + "\n")
        except:
            pass
        del active_sessions[session_id]
    return {"ok": True, "message": "登出成功"}

# 测试API
@app.get("/api/test")
async def test():
    return {"ok": True, "users": users, "active_sessions": active_sessions}

# 获取用户列表API（测试用）
@app.get("/api/users")
async def get_all_users():
    return {"ok": True, "users": users}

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
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    logs.append(json.loads(line.strip()))
                except:
                    pass
        logs.reverse()  # 最新的日志在前面
    except:
        pass
    
    return templates.TemplateResponse("admin.html", {"request": request, "username": username, "users": users, "logs": logs})

# 管理员API - 获取用户列表
@app.get("/api/admin/users")
async def get_users(request: Request):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    # 检查是否为管理员
    if not username or users.get(username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    return {"ok": True, "users": users}

# 管理员API - 创建用户
@app.post("/api/admin/users")
async def create_user(data: dict = Body(...), request: Request = None):
    session_id = request.cookies.get("session_id")
    username = active_sessions.get(session_id)
    
    # 检查是否为管理员
    if not username or users.get(username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    new_username = data.get("username")
    new_password = data.get("password")
    role = data.get("role", "user")
    
    if not new_username or not new_password:
        return {"ok": False, "error": "请填写用户名和密码"}
    
    if new_username in users:
        return {"ok": False, "error": "用户名已存在"}
    
    users[new_username] = {
        "password": new_password,
        "role": role,
        "created_at": time.time(),
        "status": "active",
        "permissions": PERMISSIONS.get(role, PERMISSIONS["user"])
    }
    
    # 记录创建用户
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "username": username, "action": "create_user", "details": {"new_username": new_username, "role": role}}, ensure_ascii=False) + "\n")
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
    
    if username not in users:
        return {"ok": False, "error": "用户不存在"}
    
    del users[username]
    
    # 记录删除用户
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "username": admin_username, "action": "delete_user", "details": {"deleted_username": username}}, ensure_ascii=False) + "\n")
    except:
        pass
    
    return {"ok": True, "message": "用户删除成功"}

# 管理员API - 修改用户
@app.put("/api/admin/users/{username}")
async def update_user(username: str, data: dict = Body(...), request: Request = None):
    session_id = request.cookies.get("session_id")
    admin_username = active_sessions.get(session_id)
    
    # 检查是否为管理员
    if not admin_username or users.get(admin_username, {}).get("role") != "admin":
        return {"ok": False, "error": "权限不足"}
    
    if username not in users:
        return {"ok": False, "error": "用户不存在"}
    
    # 更新用户信息
    if "password" in data:
        users[username]["password"] = data["password"]
    if "role" in data:
        users[username]["role"] = data["role"]
        users[username]["permissions"] = PERMISSIONS.get(data["role"], PERMISSIONS["user"])
    if "status" in data:
        users[username]["status"] = data["status"]
    
    # 记录更新用户
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "username": admin_username, "action": "update_user", "details": {"username": username, "changes": list(data.keys())}}, ensure_ascii=False) + "\n")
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

# 管理员页面模板
@app.get("/admin/template")
async def admin_template():
    return HTMLResponse("""
    <!doctype html>
    <html lang="zh-CN">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
      <title>管理员后台 - 砂石智能识别系统</title>
      <script src="https://cdn.tailwindcss.com"></script>
      <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
          min-height: 100vh;
          -webkit-font-smoothing: antialiased;
          background: #f8fafc;
        }
        .container {
          max-width: 1200px;
          margin: 0 auto;
          padding: 20px;
        }
        .header {
          background: white;
          border-radius: 12px;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
          padding: 20px;
          margin-bottom: 20px;
          display: flex;
          justify-content: space-between;
          align-items: center;
        }
        .header h1 {
          font-size: 24px;
          font-weight: 700;
          color: #1e293b;
        }
        .header .user-info {
          display: flex;
          align-items: center;
          gap: 12px;
        }
        .content {
          background: white;
          border-radius: 12px;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
          padding: 20px;
          margin-bottom: 20px;
        }
        .content h2 {
          font-size: 20px;
          font-weight: 600;
          color: #1e293b;
          margin-bottom: 16px;
        }
        .tabs {
          display: flex;
          gap: 12px;
          margin-bottom: 20px;
        }
        .tab {
          padding: 10px 20px;
          border-radius: 8px;
          cursor: pointer;
          transition: all 0.3s ease;
        }
        .tab.active {
          background: #2563eb;
          color: white;
        }
        .tab-content {
          display: none;
        }
        .tab-content.active {
          display: block;
        }
        .btn {
          padding: 8px 16px;
          border-radius: 6px;
          font-size: 14px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.3s ease;
          border: none;
          text-decoration: none;
          display: inline-block;
        }
        .btn-primary {
          background: #2563eb;
          color: white;
        }
        .btn-danger {
          background: #ef4444;
          color: white;
        }
        .btn-secondary {
          background: #64748b;
          color: white;
        }
        table {
          width: 100%;
          border-collapse: collapse;
        }
        th, td {
          padding: 12px;
          text-align: left;
          border-bottom: 1px solid #e2e8f0;
        }
        th {
          background: #f1f5f9;
          font-weight: 600;
        }
        tr:hover {
          background: #f8fafc;
        }
        .form-group {
          margin-bottom: 16px;
        }
        .form-label {
          display: block;
          font-size: 14px;
          font-weight: 500;
          color: #1e293b;
          margin-bottom: 8px;
        }
        .form-input {
          width: 100%;
          padding: 10px 12px;
          border: 1px solid #e2e8f0;
          border-radius: 6px;
          font-size: 14px;
        }
        .form-input:focus {
          outline: none;
          border-color: #2563eb;
          box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
        }
        .modal {
          position: fixed;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          background: rgba(0, 0, 0, 0.5);
          display: flex;
          align-items: center;
          justify-content: center;
          z-index: 1000;
        }
        .modal-content {
          background: white;
          border-radius: 12px;
          padding: 24px;
          width: 90%;
          max-width: 500px;
        }
        .modal-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 20px;
        }
        .modal-header h3 {
          font-size: 18px;
          font-weight: 600;
          color: #1e293b;
        }
        .modal-close {
          background: none;
          border: none;
          font-size: 24px;
          cursor: pointer;
          color: #64748b;
        }
        .modal-footer {
          display: flex;
          justify-content: flex-end;
          gap: 12px;
          margin-top: 20px;
        }
        .log-item {
          padding: 12px;
          border-bottom: 1px solid #e2e8f0;
        }
        .log-item:hover {
          background: #f8fafc;
        }
        .log-time {
          font-size: 12px;
          color: #94a3b8;
          margin-bottom: 4px;
        }
        .log-content {
          font-size: 14px;
          color: #1e293b;
        }
        @media (max-width: 768px) {
          .tabs {
            flex-wrap: wrap;
          }
          table {
            font-size: 12px;
          }
          th, td {
            padding: 8px;
          }
        }
      </style>
    </head>
    <body>
      <div class="container">
        <div class="header">
          <h1>管理员后台</h1>
          <div class="user-info">
            <span>{{ username }}</span>
            <a href="/logout" class="btn btn-secondary">退出</a>
          </div>
        </div>
        
        <div class="content">
          <div class="tabs">
            <div class="tab active" data-tab="users">用户管理</div>
            <div class="tab" data-tab="logs">日志管理</div>
            <div class="tab" data-tab="stats">统计分析</div>
          </div>
          
          <div class="tab-content active" id="users">
            <h2>用户管理</h2>
            <div style="display: flex; justify-content: flex-end; margin-bottom: 20px;">
              <button class="btn btn-primary" onclick="openCreateUserModal()">创建用户</button>
            </div>
            <table>
              <thead>
                <tr>
                  <th>用户名</th>
                  <th>角色</th>
                  <th>状态</th>
                  <th>创建时间</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {% for user in users %}
                <tr>
                  <td>{{ user }}</td>
                  <td>{{ users[user].role }}</td>
                  <td>{{ users[user].status }}</td>
                  <td>{{ datetime.fromtimestamp(users[user].created_at).strftime('%Y-%m-%d %H:%M:%S') }}</td>
                  <td>
                    <button class="btn btn-primary" onclick="openEditUserModal('{{ user }}')">编辑</button>
                    <button class="btn btn-danger" onclick="deleteUser('{{ user }}')">删除</button>
                  </td>
                </tr>
                {% endfor %}
              </tbody>
            </table>
          </div>
          
          <div class="tab-content" id="logs">
            <h2>日志管理</h2>
            <div style="max-height: 500px; overflow-y: auto;">
              {% for log in logs %}
              <div class="log-item">
                <div class="log-time">{{ log.timestamp }}</div>
                <div class="log-content">{{ log.username }} - {{ log.action }}
                  {% if log.details %}
                  <br><small>{{ log.details }}</small>
                  {% endif %}
                </div>
              </div>
              {% endfor %}
            </div>
          </div>
          
          <div class="tab-content" id="stats">
            <h2>统计分析</h2>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px;">
              <div style="background: #f1f5f9; padding: 20px; border-radius: 8px;">
                <h3>总用户数</h3>
                <p style="font-size: 24px; font-weight: 700;">{{ users|length }}</p>
              </div>
              <div style="background: #f1f5f9; padding: 20px; border-radius: 8px;">
                <h3>管理员数</h3>
                <p style="font-size: 24px; font-weight: 700;">{{ [user for user in users if users[user].role == 'admin']|length }}</p>
              </div>
              <div style="background: #f1f5f9; padding: 20px; border-radius: 8px;">
                <h3>活跃用户</h3>
                <p style="font-size: 24px; font-weight: 700;">{{ [user for user in users if users[user].status == 'active']|length }}</p>
              </div>
              <div style="background: #f1f5f9; padding: 20px; border-radius: 8px;">
                <h3>已封禁用户</h3>
                <p style="font-size: 24px; font-weight: 700;">{{ [user for user in users if users[user].status == 'banned']|length }}</p>
              </div>
            </div>
          </div>
        </div>
      </div>
      
      <!-- 创建用户模态框 -->
      <div class="modal" id="createUserModal" style="display: none;">
        <div class="modal-content">
          <div class="modal-header">
            <h3>创建用户</h3>
            <button class="modal-close" onclick="closeCreateUserModal()">&times;</button>
          </div>
          <form id="createUserForm">
            <div class="form-group">
              <label class="form-label">用户名</label>
              <input type="text" class="form-input" id="newUsername" required>
            </div>
            <div class="form-group">
              <label class="form-label">密码</label>
              <input type="password" class="form-input" id="newPassword" required>
            </div>
            <div class="form-group">
              <label class="form-label">角色</label>
              <select class="form-input" id="newRole">
                <option value="user">普通用户</option>
                <option value="admin">管理员</option>
              </select>
            </div>
            <div class="modal-footer">
              <button type="button" class="btn btn-secondary" onclick="closeCreateUserModal()">取消</button>
              <button type="submit" class="btn btn-primary">创建</button>
            </div>
          </form>
        </div>
      </div>
      
      <!-- 编辑用户模态框 -->
      <div class="modal" id="editUserModal" style="display: none;">
        <div class="modal-content">
          <div class="modal-header">
            <h3>编辑用户</h3>
            <button class="modal-close" onclick="closeEditUserModal()">&times;</button>
          </div>
          <form id="editUserForm">
            <input type="hidden" id="editUsername">
            <div class="form-group">
              <label class="form-label">密码</label>
              <input type="password" class="form-input" id="editPassword" placeholder="留空表示不修改">
            </div>
            <div class="form-group">
              <label class="form-label">角色</label>
              <select class="form-input" id="editRole">
                <option value="user">普通用户</option>
                <option value="admin">管理员</option>
              </select>
            </div>
            <div class="form-group">
              <label class="form-label">状态</label>
              <select class="form-input" id="editStatus">
                <option value="active">活跃</option>
                <option value="banned">已封禁</option>
              </select>
            </div>
            <div class="modal-footer">
              <button type="button" class="btn btn-secondary" onclick="closeEditUserModal()">取消</button>
              <button type="submit" class="btn btn-primary">保存</button>
            </div>
          </form>
        </div>
      </div>
      
      <script>
        // 标签切换
        document.querySelectorAll('.tab').forEach(tab => {
          tab.addEventListener('click', function() {
            // 移除所有标签的活跃状态
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            // 添加当前标签的活跃状态
            this.classList.add('active');
            // 隐藏所有内容
            document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
            // 显示对应内容
            const tabId = this.getAttribute('data-tab');
            document.getElementById(tabId).classList.add('active');
          });
        });
        
        // 打开创建用户模态框
        function openCreateUserModal() {
          document.getElementById('createUserModal').style.display = 'flex';
        }
        
        // 关闭创建用户模态框
        function closeCreateUserModal() {
          document.getElementById('createUserModal').style.display = 'none';
          document.getElementById('createUserForm').reset();
        }
        
        // 打开编辑用户模态框
        function openEditUserModal(username) {
          // 这里应该从服务器获取用户信息
          // 为了演示，我们直接设置默认值
          document.getElementById('editUsername').value = username;
          document.getElementById('editUserModal').style.display = 'flex';
        }
        
        // 关闭编辑用户模态框
        function closeEditUserModal() {
          document.getElementById('editUserModal').style.display = 'none';
          document.getElementById('editUserForm').reset();
        }
        
        // 创建用户表单提交
        document.getElementById('createUserForm').addEventListener('submit', async function(e) {
          e.preventDefault();
          
          const username = document.getElementById('newUsername').value;
          const password = document.getElementById('newPassword').value;
          const role = document.getElementById('newRole').value;
          
          try {
            const response = await fetch('/api/admin/users', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ username, password, role })
            });
            
            const result = await response.json();
            if (result.ok) {
              alert('用户创建成功');
              closeCreateUserModal();
              // 刷新页面
              window.location.reload();
            } else {
              alert('创建失败：' + result.error);
            }
          } catch (error) {
            alert('创建失败：' + error.message);
          }
        });
        
        // 编辑用户表单提交
        document.getElementById('editUserForm').addEventListener('submit', async function(e) {
          e.preventDefault();
          
          const username = document.getElementById('editUsername').value;
          const password = document.getElementById('editPassword').value;
          const role = document.getElementById('editRole').value;
          const status = document.getElementById('editStatus').value;
          
          const data = {};
          if (password) data.password = password;
          data.role = role;
          data.status = status;
          
          try {
            const response = await fetch(`/api/admin/users/${username}`, {
              method: 'PUT',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(data)
            });
            
            const result = await response.json();
            if (result.ok) {
              alert('用户更新成功');
              closeEditUserModal();
              // 刷新页面
              window.location.reload();
            } else {
              alert('更新失败：' + result.error);
            }
          } catch (error) {
            alert('更新失败：' + error.message);
          }
        });
        
        // 删除用户
        function deleteUser(username) {
          if (confirm('确定要删除用户 ' + username + ' 吗？')) {
            fetch(`/api/admin/users/${username}`, {
              method: 'DELETE'
            })
            .then(response => response.json())
            .then(result => {
              if (result.ok) {
                alert('用户删除成功');
                // 刷新页面
                window.location.reload();
              } else {
                alert('删除失败：' + result.error);
              }
            })
            .catch(error => {
              alert('删除失败：' + error.message);
            });
          }
        }
      </script>
    </body>
    </html>
    """)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)