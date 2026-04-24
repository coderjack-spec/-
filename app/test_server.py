
# 这是一个最小化的测试服务器，只保留核心功能！
from __future__ import annotations
from fastapi import FastAPI, File, Request, UploadFile, Body
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="砂石智能识别与检测系统 - 测试版")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    # 简单的首页测试
    return templates.TemplateResponse(
        "index.html", {"request": request, "features": {
            "feature1": {"title": "砂石种类识别"},
            "feature2": {"title": "水泥指标预测"},
            "feature3": {"title": "混凝土强度预测"},
        }}
    )

@app.get("/test", response_class=HTMLResponse)
def test_page(request: Request):
    # 简单测试页面
    return """
    <html>
        <body>
            <h1>服务器正常工作!</h1>
            <p>如果你能看到这个页面，说明服务器没问题!</p>
            <p><a href="/">回到首页</a></p>
        </body>
    </html>
    """

print("="*50)
print("测试服务器已准备好!")
print("访问 http://127.0.0.1:8000 或者 http://127.0.0.1:8000/test")
print("="*50)
