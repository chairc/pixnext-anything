@echo off
chcp 65001 >nul
echo ========================================
echo   图片语义智能检索系统 启动中...
echo ========================================
echo.

REM 检查Python环境
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到Python环境，请先安装Python 3.8+
    pause
    exit /b 1
)

REM 检查依赖
echo [1/2] 检查依赖...
pip show streamlit >nul 2>&1
if errorlevel 1 (
    echo [安装] 正在安装依赖包...
    pip install -r requirements.txt
)

REM 启动Streamlit应用
echo [2/2] 启动应用...
echo.
echo 浏览器将自动打开 http://localhost:8501
echo 按 Ctrl+C 停止服务
echo.
streamlit run app.py --server.headless=true
