"""图片语义智能检索系统 - Streamlit可视化UI界面

提供文件夹导入、模型模式切换、文字搜图、图片传图检索、
结果可视化展示、数据管理等交互功能。
"""
import os
import logging
import streamlit as st
from PIL import Image

# 配置日志输出到控制台
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

from core.service import ImageSearchService
import config

# ============ 页面配置 ============
st.set_page_config(
    page_title="图片语义智能检索系统",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============ 初始化服务 ============
@st.cache_resource
def get_service() -> ImageSearchService:
    """获取全局服务实例（缓存）"""
    return ImageSearchService()


service = get_service()


# ============ 侧边栏 ============
with st.sidebar:
    # 添加LOGO（三种方式任选其一）

    # 方式1: 使用本地图片文件（推荐）
    # logo_path = os.path.join(os.path.dirname(__file__), "assets", "logo.png")
    # if os.path.exists(logo_path):
    #     st.image(logo_path, width=150)

    # 方式2: 使用在线图片URL
    # st.image("https://example.com/your-logo.png", width=150)

    # 方式3: 使用emoji和文字组合
    st.markdown(
        """
        <div style="text-align: center; padding: 0 0;">
            <h1 style="margin: 0; font-size: 2.5em;">🔍</h1>
            <h3 style="margin: 0 0; color: #FF4B4B;">PixNext</h3>
            <p style="margin: 0; color: #666; font-size: 0.9em;">图片语义智能检索</p>
        </div>
        <hr style="margin: 10px 0;">
        """,
        unsafe_allow_html=True
    )
    # 标题
    st.title("⚙️ 系统设置")

    # 模型模式切换
    st.header("模型模式")

    if "model_mode" not in st.session_state:
        st.session_state["model_mode"] = service.model_mode

    def on_mode_change():
        service.set_model_mode(st.session_state["model_mode"])

    model_mode = st.radio(
        "选择推理模式",
        options=["local", "cloud"],
        format_func=lambda x: "🖥️ 本地离线模式" if x == "local" else "☁️ 云端API模式",
        key="model_mode",
        on_change=on_mode_change,
    )

    if model_mode == "local":
        st.subheader("本地离线模式配置")
        st.write("本地离线模式下，系统将使用本地安装的模型进行推理。")

    # 云端API配置
    if model_mode == "cloud":
        st.subheader("Chat配置")
        api_key = st.text_input("API Key", value=config.CLOUD_API_KEY, type="password")
        api_base = st.text_input("API URL", value=config.CLOUD_API_BASE_URL)
        model_name = st.text_input("模型名称", value=config.CLOUD_MODEL_NAME)
        st.subheader("Embedding配置")
        embed_api_key = st.text_input("Embed API Key", value=config.CLOUD_EMBED_API_KEY, type="password")
        embed_base = st.text_input("Embed API URL", value=config.CLOUD_EMBED_API_BASE_URL)
        embed_model = st.text_input("Embed模型名称", value=config.CLOUD_EMBED_MODEL)
        embed_dim = st.number_input("Embed维度", value=config.CLOUD_EMBED_DIM, min_value=100, max_value=1024)

        if api_key:
            config.CLOUD_API_KEY = api_key
        if api_base:
            config.CLOUD_API_BASE_URL = api_base
        if model_name:
            config.CLOUD_MODEL_NAME = model_name
        if embed_api_key:
            config.CLOUD_EMBED_API_KEY = embed_api_key
        if embed_base:
            config.CLOUD_EMBED_API_BASE_URL = embed_base
        if embed_model:
            config.CLOUD_EMBED_MODEL = embed_model
        if embed_dim:
            config.CLOUD_EMBED_DIM = embed_dim

    # 检索参数
    st.header("检索参数")
    top_k = st.slider("返回结果数量", min_value=1, max_value=100, value=config.DEFAULT_TOP_K)
    threshold = st.slider(
        "最低相似度阈值",
        min_value=0.0,
        max_value=1.0,
        value=config.DEFAULT_SIMILARITY_THRESHOLD,
        step=0.05,
    )

    # 系统信息
    st.header("系统信息")
    image_count = service.get_image_count()
    st.metric("已入库图片", image_count)

    # 路径修复
    st.header("路径修复")
    new_root = st.text_input("指定新图片根目录（批量迁移修复）")
    if st.button("🔧 执行路径修复"):
        with st.spinner("正在修复路径..."):
            result = service.repair_paths(new_root=new_root if new_root else None)
            st.success(
                f"修复完成: 检测 {result['total']} 条异常, "
                f"成功修复 {result['repaired']} 条, "
                f"文件丢失 {result['lost']} 条"
            )

    # 数据管理
    st.header("数据管理")
    if st.button("🗑️ 清空所有数据", type="secondary"):
        st.session_state["confirm_clear"] = True

    if st.session_state.get("confirm_clear"):
        st.warning("确认要清空所有数据吗？此操作不可恢复！")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ 确认清空"):
                service.clear_all_data()
                st.session_state["confirm_clear"] = False
                st.success("数据已清空")
                st.rerun()
        with col2:
            if st.button("❌ 取消"):
                st.session_state["confirm_clear"] = False
                st.rerun()


# ============ 主内容区 ============
tab_ingest, tab_text_search, tab_image_search, tab_data = st.tabs(
    ["📦 数据入库", "📝 文字搜图", "🖼️ 以图搜图", "📊 数据管理"]
)

# ============ 数据入库Tab ============
with tab_ingest:
    st.header("图片批量导入入库")

    folder_path = st.text_input(
        "请输入图片文件夹路径",
        placeholder="例如: D:\\photos 或 /home/user/images",
    )

    if st.button("🚀 开始导入", type="primary", width="stretch"):
        if not folder_path or not os.path.isdir(folder_path):
            st.error("请输入有效的文件夹路径")
        else:
            progress_bar = st.progress(0)
            status_text = st.empty()

            def on_progress(current, total, file_path):
                pct = current / total if total > 0 else 0
                progress_bar.progress(pct)
                status_text.text(f"正在处理 ({current}/{total}): {os.path.basename(file_path)}")

            result = service.ingest_folder(folder_path, progress_callback=on_progress)
            progress_bar.progress(1.0)

            if result['success'] > 0:
                st.success(
                    f"入库完成！共扫描 {result['total']} 张图片，"
                    f"成功 {result['success']} 张，"
                    f"跳过(已存在) {result['skipped']} 张，"
                    f"失败 {result['failed']} 张"
                )
            else:
                st.warning(
                    f"入库完成，但无图片成功入库。"
                    f"共扫描 {result['total']} 张，失败 {result['failed']} 张，"
                    f"跳过 {result['skipped']} 张"
                )

            if result.get('errors'):
                with st.expander(f"查看失败详情（{len(result['errors'])} 条）"):
                    for err in result['errors'][:20]:
                        st.text(err)
                    if len(result['errors']) > 20:
                        st.text(f"... 还有 {len(result['errors']) - 20} 条错误")

    # 启动时自动校验
    if st.button("🔍 启动路径校验"):
        with st.spinner("正在校验路径..."):
            check_result = service.startup_check()
            st.info(
                f"校验完成: 共 {check_result['total_images']} 张图片, "
                f"正常 {check_result['normal']} 张, "
                f"异常 {check_result['error']} 张"
            )
            if check_result["repair_result"]["total"] > 0:
                r = check_result["repair_result"]
                st.success(
                    f"路径修复: 检测 {r['total']} 条异常, "
                    f"修复 {r['repaired']} 条, "
                    f"丢失 {r['lost']} 条"
                )


# ============ 文字搜图Tab ============
with tab_text_search:
    st.header("文字语义搜图")

    query_text = st.text_input(
        "输入图片描述文字",
        placeholder="例如: 蓝天白云下的海边沙滩",
    )

    if st.button("🔍 搜索", type="primary") or st.session_state.get("text_search_trigger"):
        if not query_text.strip():
            st.warning("请输入搜索文字")
        else:
            with st.spinner("正在搜索..."):
                results = service.search_by_text(
                    query_text, top_k=top_k, threshold=threshold
                )

            if not results:
                st.info("未找到匹配的图片，请尝试调整描述或降低相似度阈值")
            else:
                st.success(f"找到 {len(results)} 张匹配图片")
                # 以网格方式展示结果
                cols_per_row = 4
                for i in range(0, len(results), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        if i + j < len(results):
                            item = results[i + j]
                            with col:
                                try:
                                    if os.path.isfile(item["file_path"]):
                                        img = Image.open(item["file_path"])
                                        st.image(img, width="stretch")
                                    else:
                                        st.warning("图片文件不存在")
                                except Exception:
                                    st.warning("图片加载失败")
                                st.caption(f"**{item['file_name']}**")
                                st.caption(f"相似度: {item['similarity']:.2%}")
                                with st.expander("语义描述"):
                                    st.write(item["semantic_text"])


# ============ 以图搜图Tab ============
with tab_image_search:
    st.header("以图搜图")

    uploaded_file = st.file_uploader(
        "上传待检索图片",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_file is not None:
        # 展示上传的图片
        query_image = Image.open(uploaded_file)
        st.image(query_image, caption="上传的图片", width=300)

        if st.button("🔍 以图搜图", type="primary"):
            with st.spinner("正在搜索相似图片..."):
                results = service.search_by_image(
                    query_image, top_k=top_k, threshold=threshold
                )

            if not results:
                st.info("未找到相似图片，请尝试降低相似度阈值")
            else:
                st.success(f"找到 {len(results)} 张相似图片")
                cols_per_row = 4
                for i in range(0, len(results), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        if i + j < len(results):
                            item = results[i + j]
                            with col:
                                try:
                                    if os.path.isfile(item["file_path"]):
                                        img = Image.open(item["file_path"])
                                        st.image(img, width="stretch")
                                    else:
                                        st.warning("图片文件不存在")
                                except Exception:
                                    st.warning("图片加载失败")
                                st.caption(f"**{item['file_name']}**")
                                st.caption(f"相似度: {item['similarity']:.2%}")
                                with st.expander("语义描述"):
                                    st.write(item["semantic_text"])


# ============ 数据管理Tab ============
with tab_data:
    st.header("数据管理")

    images = service.get_all_images()

    if not images:
        st.info("暂无入库数据，请先导入图片")
    else:
        st.subheader(f"已入库图片列表（共 {len(images)} 张）")

        # 筛选
        status_filter = st.selectbox(
            "按路径状态筛选",
            options=["all", "normal", "path_error", "file_lost"],
            format_func=lambda x: {
                "all": "全部",
                "normal": "✅ 正常",
                "path_error": "⚠️ 路径异常",
                "file_lost": "❌ 文件丢失",
            }.get(x, x),
        )

        if status_filter != "all":
            images = [img for img in images if img.get("path_status") == status_filter]

        # 分页展示
        page_size = 20
        total_pages = max(1, (len(images) + page_size - 1) // page_size)
        page = st.number_input("页码", min_value=1, max_value=total_pages, value=1)
        start = (page - 1) * page_size
        end = start + page_size
        page_images = images[start:end]

        for img in page_images:
            with st.container():
                col1, col2, col3 = st.columns([1, 3, 1])
                with col1:
                    try:
                        if os.path.isfile(img["file_path"]):
                            st.image(Image.open(img["file_path"]), width=100)
                        else:
                            st.warning("文件不可用")
                    except Exception:
                        st.warning("加载失败")
                with col2:
                    status_emoji = {"normal": "✅", "path_error": "⚠️", "file_lost": "❌"}.get(
                        img.get("path_status", ""), ""
                    )
                    st.write(f"**{img['file_name']}** {status_emoji}")
                    st.write(f"路径: `{img['file_path']}`")
                    st.write(f"分辨率: {img.get('image_resolution', 'N/A')} | "
                             f"大小: {img.get('file_size', 0) // 1024}KB")
                    if img.get("semantic_text"):
                        with st.expander("查看语义描述"):
                            st.write(img["semantic_text"])
                with col3:
                    if st.button("🗑️ 删除", key=f"del_{img['id']}"):
                        service.delete_image(img["id"])
                        st.success("已删除")
                        st.rerun()
