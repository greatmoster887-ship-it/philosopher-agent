# Philosopher Agent 🧠

一个用哲学书籍的思维模式来分析问题的 AI Agent。让哲学家走进现实帮你解决实际问题。

## 架构

```
📥 喂书（ingest.py）
  PDF/EPUB → 解析文字 → 智能分块 → 噪音过滤 → 向量嵌入 → ChromaDB

📤 提问（query.py）
  你的问题 → 向量检索 → 相关哲学段落 → Claude API → 用书中思维分析
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

编辑 `.env` 文件：

```
ANTHROPIC_API_KEY=sk-ant-你的key
```

### 3. 喂书

把 PDF/EPUB 丢进 `data/books/`，然后：

```bash
# 默认模式（用 Haiku 做智能过滤，效果好）
python ingest.py

# 纯本地模式（不调 API，零费用，仅用本地规则过滤）
python ingest.py --no-llm
```

### 4. 提问

```bash
# 交互模式
python query.py

# 单次提问
python query.py "如何理解矛盾的对立统一？"

# 查看已入库的书籍
python query.py --preview
```

## 过滤模式对比

| 模式 | 命令 | API 费用 | 过滤精度 | 适用场景 |
|------|------|---------|---------|---------|
| LLM 过滤 | `python ingest.py` | ~¥0.5-2/本 | 高 | 正常使用 |
| 纯本地 | `python ingest.py --no-llm` | 免费 | 中高 | 余额不足 / 大量喂书 |

## 技术栈

| 组件 | 用途 | 特点 |
|------|------|------|
| PyMuPDF | PDF 解析 | 文字层 + OCR（扫描版） |
| ebooklib + BeautifulSoup | EPUB 解析 | HTML 内容提取 |
| sentence-transformers | 向量嵌入 | 免费本地模型，中文优化 |
| ChromaDB | 向量存储 | 本地 SQLite，零配置 |
| Tesseract | OCR | 扫描版 PDF 文字识别 |
| Anthropic API | 推理 | Claude 模型 |
