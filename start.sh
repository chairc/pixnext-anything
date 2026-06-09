#!/bin/bash
echo "========================================"
echo "  图片语义智能检索系统 启动中..."
echo "========================================"
echo ""

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "[错误] 未检测到Python环境，请先安装Python 3.8+"
    exit 1
fi

# 检查依赖
echo "[1/2] 检查依赖..."
if ! python3 -c "import streamlit" &> /dev/null; then
    echo "[安装] 正在安装依赖包..."
    pip3 install -r requirements.txt
fi

# 启动Streamlit应用
echo "[2/2] 启动应用..."
echo ""
echo "浏览器将自动打开 http://localhost:8501"
echo "按 Ctrl+C 停止服务"
echo ""
streamlit run app.py --server.headless=true
