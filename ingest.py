"""
philosopher-agent — 喂书脚本
用法：把 PDF/EPUB 丢进 data/books/，然后运行 `python ingest.py`
三层清洗：结构清洗 → LLM / 规则过滤 → 向量化入库
"""

import os
import sys
import re
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv

# Windows GBK 编码修复
sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()


# ── 工具函数 ────────────────────────────────────────────────────────────

def _extract_response_text(response) -> str:
    """
    安全提取 API 回复的文本内容。
    新版 SDK 可能返回 thinking block，需要筛选 type=="text" 的 block。
    """
    for block in response.content:
        if hasattr(block, "text"):
            return block.text
    # 兜底：尝试用 .text 属性
    return response.content[0].text if hasattr(response.content[0], "text") else ""


def _model_without_thinking(model: str) -> str:
    """返回不带 thinking 的模型版本后缀"""
    # 新版模型默认开启 thinking，我们用 disable_thinking 或者用老模型
    return model


# ── 第一步：解析 PDF / EPUB ────────────────────────────────────────────

def pdf_has_text(filepath: str) -> bool:
    """检测 PDF 是否包含可提取的文字（还是扫描图片）"""
    import fitz
    doc = fitz.open(filepath)
    for i in range(min(5, len(doc))):
        if doc[i].get_text("text").strip():
            doc.close()
            return True
    doc.close()
    return False


def parse_pdf(filepath: str) -> str:
    """用 PyMuPDF 提取 PDF 全文。如果无文字，尝试 OCR。"""
    import fitz

    doc = fitz.open(filepath)

    # 先快速检测前3页有没有文字
    has_text = False
    for i in range(min(3, len(doc))):
        if doc[i].get_text("text").strip():
            has_text = True
            break

    if has_text:
        full_text_parts = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            lines = [line.strip() for line in text.split("\n") if len(line.strip()) > 3]
            if lines:
                full_text_parts.append("\n".join(lines))
        doc.close()
        raw_text = "\n\n".join(full_text_parts)
    else:
        # 扫描版 PDF，直接用 OCR
        doc.close()
        print(f"    ⚠ 可能是扫描版 PDF（无文字层），尝试 OCR...")
        raw_text = parse_pdf_ocr(filepath)

    # 结构清洗：砍头去尾
    pages = raw_text.split("\n\f")
    if len(pages) > 20:
        cut_start = max(1, int(len(pages) * 0.05))
        cut_end = max(1, int(len(pages) * 0.95))
        pages = pages[cut_start:cut_end]

    return "\n\n".join(pages)


def parse_pdf_ocr(filepath: str) -> str:
    """
    用 pytesseract 对扫描版 PDF 做 OCR。
    逐页处理，每页独立 try/except，单页失败不中断全书。
    """
    import fitz
    from PIL import Image
    import io
    import pytesseract

    # 尝试常见安装路径
    for tesseract_path in [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]:
        if os.path.exists(tesseract_path):
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
            break

    doc = fitz.open(filepath)
    total_pages = len(doc)
    all_text = []
    failed_pages = 0

    for page_num in range(total_pages):
        try:
            page = doc[page_num]
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img, lang="chi_sim+eng")
            lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 3]
            if lines:
                all_text.append("\n".join(lines))
        except Exception as e:
            failed_pages += 1
            if failed_pages <= 3:
                # 只报前3个错误，避免刷屏
                pass  # silent skip

        if (page_num + 1) % 30 == 0:
            print(f"    OCR 进度: {page_num + 1}/{total_pages} 页", end="\r")

    doc.close()

    result = "\n\n".join(all_text)
    print(f"    OCR 完成: {total_pages} 页 → {len(result)} 字符"
          + (f" (跳过 {failed_pages} 页)" if failed_pages else ""))
    return result


def parse_epub(filepath: str) -> str:
    """用 ebooklib + BeautifulSoup 提取 EPUB 全文"""
    from ebooklib import epub
    from bs4 import BeautifulSoup

    book = epub.read_epub(filepath)
    full_text_parts = []

    for item in book.get_items_of_type(9):
        soup = BeautifulSoup(item.get_content(), "html.parser")
        for tag in soup(["style", "script", "nav", "header", "footer"]):
            tag.decompose()

        text = soup.get_text()
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if lines:
            full_text_parts.append("\n".join(lines))

    return "\n\n".join(full_text_parts)


def parse_book(filepath: str) -> tuple[str, str]:
    """返回 (书名, 全文)"""
    name = Path(filepath).stem
    ext = Path(filepath).suffix.lower()

    if ext == ".pdf":
        text = parse_pdf(filepath)
    elif ext == ".epub":
        text = parse_epub(filepath)
    else:
        raise ValueError(f"不支持的文件格式: {ext}（只支持 PDF 和 EPUB）")

    return name, text


# ── 第二步：智能分块 ──────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[dict]:
    """把全书切成 1000 字符左右的块，相邻块重叠 150 字符"""
    chunks = []
    paragraphs = text.split("\n\n")
    current_chunk = ""
    chunk_index = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += para + "\n\n"
        else:
            if len(current_chunk.strip()) > 100:
                chunks.append({
                    "index": chunk_index,
                    "text": current_chunk.strip(),
                })
                chunk_index += 1
            overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = overlap_text + para + "\n\n"

    if len(current_chunk.strip()) > 100:
        chunks.append({
            "index": chunk_index,
            "text": current_chunk.strip(),
        })

    return chunks


# ── 第三步：过滤（LLM + 本地规则双保险） ──────────────────────────────

# ═══════ 噪音特征库 ═══════
# 三级权重：低(1-3)=弱信号  中(4-6)=强信号  高(7+)=确定噪音

NOISE_PATTERNS = [
    # ── 目录/章节标题孤行（高权重：单独一行就是噪音）──
    (r"^\s*目\s*录\s*$", 8),
    (r"^\s*第[一二三四五六七八九十百千\d]+章\s*$", 6),
    (r"^\s*第[一二三四五六七八九十百千\d]+节\s*$", 6),
    (r"^\s*[IVX]+\.\s*$", 4),
    (r"^\d+\.\d+\.\d+\s", 4),
    # ── 出版/版权信息（高权重）──
    (r"ISBN|CIP数据|图书在版编目", 8),
    (r"版权所有|翻印必究|侵权必究", 8),
    (r"出版社|出版集团|出版发行", 5),
    (r"印张|开本|印数|版次|印次|字数", 5),
    (r"定价[：:]\s*\d", 6),
    (r"责任编辑|封面设计|版式设计|责任校对", 6),
    # ── 参考文献/索引（高权重）──
    (r"^参考文献$|^引用文献$|^参考书目$|^进一步阅读$", 8),
    (r"人名索引|主题索引|术语表|词汇表|附录目次", 7),
    # ── 译者序/出版说明（高权重）──
    (r"译者序|译者前言|译者的话|译后记", 7),
    (r"出版说明|编者按|编者的话|代序", 7),
    (r"谨以此书|献给.*$|纪念版序|新版序言|修订版序", 6),
    # ── 插图/表格说明 ──
    (r"^图\d+[：:\.\)]", 5),
    (r"^表\d+[：:\.\)]", 5),
    (r"如上图|如下图|见上图|见下图|如图所示", 3),
    (r"^图表来源|^图片来源|^数据来源", 4),
    # ── 纯数字/页码孤行 ──
    (r"^\s*\d{1,4}\s*$", 5),
    (r"^\s*[IVX]+\.?\s*$", 4),
    (r"^\s*·\s*\d+\s*·\s*$", 5),  # · 1 ·
    (r"^\s*-\s*\d+\s*-\s*$", 5),  # - 1 -
    # ── OCR 特有噪音 ──
    (r"^\s*[oO0]\s*$", 2),           # OCR 把页码识别成 o
    (r"^[A-Z]{2,}\s*$", 2),          # 全是无意义大写字母
    (r"[a-z]{3,}[A-Z]{3,}", 2),      # 大小写混乱（OCR 乱码）
    (r"\b[A-Z]{3,}\b", 1),           # 连续大写单词
    # ── 纯标点/装饰线 ──
    (r"^[\.\-\=\*\_\~\#]{5,}$", 7),
    (r"^\s*[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮]\s*$", 5),
    # ── 脚注/尾注标记 ──
    (r"^\[\d+\].{0,5}$", 2),         # [1] 单独一行
    (r"^\d+\s*\[注\]", 3),
    # ── 文件名/路径（扫描件偶尔残留）──
    (r"\.pdf|\.epub|\.doc|\.txt|z-library|1lib", 7),
    # ── 空壳/极短行 ──
    (r"^\s*$", 2),
    (r"^.{1,5}$", 2),                # 极短行（通常页码或碎片）
]

# ═══════ 内容正向信号（分数越多越像哲学内容）═══════
CONTENT_SIGNALS = [
    # 哲学概念词
    (r"矛盾|辩证|唯物|唯心|实践|认识|真理|本质|现象", 2),
    (r"阶级|革命|斗争|生产|经济|社会|政治|历史", 2),
    (r"对立.*统一|量变.*质变|否定.*否定", 3),
    (r"分析|批判|论证|推理|归纳|演绎", 1),
    # 句子结构（有主谓宾的完整句子）
    (r"。|；|！|\?|？|！", 2),
    (r"是\w{2,10}的", 1),
    (r"认为|指出|说明|证明|表明|表示", 1),
    # 长段落（超过200字的稠密文字很可能是内容）
    (r".{200,}", 3),
    # 中文为主（中文 char 占比高）
    (r"[一-鿿]{50,}", 3),
    (r"[一-鿿]{100,}", 3),
]


def is_likely_noise(text: str) -> tuple[bool, int]:
    """
    增强版本地规则判定。
    负向检测（噪音特征）+ 正向检测（内容信号），综合判定。
    返回 (是否噪音, 置信度分数)，>= 7 为噪音。
    """
    noise_score = 0
    content_score = 0

    # ── 负向：噪音特征 ──
    for pattern, weight in NOISE_PATTERNS:
        if re.search(pattern, text, re.MULTILINE):
            noise_score += weight

    # ── 正向：内容信号 ──
    for pattern, weight in CONTENT_SIGNALS:
        if re.search(pattern, text, re.MULTILINE):
            content_score += weight

    # ── 结构维度 ──
    stripped = text.strip()
    text_len = len(stripped)

    # 太短：大概率是噪音
    if text_len < 30:
        noise_score += 4
    elif text_len < 80:
        noise_score += 2
    # 较长：大概率是内容
    if text_len > 300:
        content_score += 3
    if text_len > 500:
        content_score += 2

    # 字符构成：中文字符占比
    chinese_chars = len(re.findall(r"[一-鿿]", text))
    total_chars = max(len(re.sub(r"\s", "", text)), 1)
    cn_ratio = chinese_chars / total_chars

    # 中文字符太少 → 噪音
    if cn_ratio < 0.3:
        noise_score += 5
    elif cn_ratio < 0.5:
        noise_score += 2
    elif cn_ratio > 0.7:
        content_score += 3

    # OCR 乱码特征：大小写字母+数字+符号混乱
    garbage_chars = len(re.findall(r"[a-zA-Z0-9\@\#\$\%\^\&\*\(\)\[\]\{\}\|\\\/\<\>\+\=]", text))
    if garbage_chars > text_len * 0.3:
        noise_score += 5

    # 标点符号密度异常（没有标点的长文本是OCR失败产物）
    # 标点符号（注意中英文标点都要覆盖）
    punctuation = len(re.findall(
        r"[、。，、；：！？“”‘’"
        r"（）《》\.,;:!?\(\)\[\]]", text))
    if text_len > 100 and punctuation < text_len * 0.02:
        noise_score += 4  # 几乎没有标点 → OCR 乱码或目录

    # ── 终裁 ──
    final_score = noise_score - content_score

    return final_score >= 7, final_score


def filter_chunks_local(chunks: list[dict], book_name: str) -> list[dict]:
    """
    纯本地规则过滤，不调任何 API。
    噪音阈值更严格，因为本地规则的区分度不如 LLM 精细。"""
    filtered = []
    noise_count = 0
    for c in chunks:
        is_noise, score = is_likely_noise(c["text"])
        if is_noise:
            noise_count += 1
        else:
            filtered.append(c)
    pct = 100 * len(filtered) // max(len(chunks), 1)
    print(f"  🏠 本地规则过滤: {len(filtered)}/{len(chunks)} 块 ({pct}%), 砍掉 {noise_count} 块")
    return filtered


def filter_chunks_llm(chunks: list[dict], book_name: str) -> list[dict]:
    """
    用 Claude Haiku 做二分类过滤。
    对政治敏感内容会自动回退到本地规则。
    """
    from anthropic import Anthropic

    client = Anthropic()
    filtered = []
    batch_size = 30
    total = len(chunks)

    print(f"  📖 {book_name}: 共 {total} 块，开始 LLM 过滤...")

    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch = chunks[batch_start:batch_end]

        parts = []
        for i, chunk in enumerate(batch):
            parts.append(f"[{i}]\n{chunk['text'][:1200]}\n")

        batch_text = "\n---\n".join(parts)

        batch_prompt = f"""你是学术文本分类器。下面是从《{book_name}》中截取的 {len(batch)} 个片段。

判断每个片段是「内容」(1)还是「噪音」(0)。
- 内容(1)：论证、思辨、概念分析、伦理讨论、政治哲学、社会批判、历史分析、理论阐述
- 噪音(0)：目录、版权信息、索引、参考文献、插图说明、译者序、作者简介、空白页

严格只回复一行以 [ 开头、以 ] 结尾的 JSON 数组，数组元素是 "编号,判定" 格式的字符串。
正确示例：["0,1","1,0","2,1","3,1","4,0","5,1","6,0","7,1","8,1","9,0","10,0","11,1","12,0","13,1","14,0","15,1","16,1","17,1","18,0","19,0","20,1","21,0","22,0","23,1","24,1","25,0","26,1","27,1","28,1","29,1"]
所有 {len(batch)} 个片段都必须有判定。不要任何解释文字。"""

        try:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=4096,
                system=batch_prompt,
                messages=[
                    {"role": "user", "content": batch_text}
                ],
            )

            result_text = _extract_response_text(response).strip()
            result_text = re.sub(r"```json\s*|\s*```", "", result_text)

            try:
                # 标准格式: ["0,1", "1,0", ...]
                results = json.loads(result_text)
                if isinstance(results, list):
                    for item in results:
                        if isinstance(item, str) and "," in item:
                            idx_str, label = item.split(",", 1)
                            idx = int(idx_str.strip())
                            label = int(label.strip())
                            if label == 1 and idx < len(batch):
                                filtered.append(batch[idx])
                        elif isinstance(item, str):
                            # 单个编号（如 ["1", "5", "7"]），视为保留
                            idx = int(item.strip())
                            if idx < len(batch):
                                filtered.append(batch[idx])
                        elif isinstance(item, int):
                            if item == 1:
                                # 没有编号，按顺序（罕见）
                                pass
            except (json.JSONDecodeError, ValueError, AttributeError) as e:
                # JSON 解析失败，用本地规则兜底（不保留全部噪音）
                print(f"\n    ⚠ JSON 解析失败，回退本地规则: {e}")
                print(f"    原始: {result_text[:150]}")
                for chunk in batch:
                    is_noise, _ = is_likely_noise(chunk["text"])
                    if not is_noise:
                        filtered.append(chunk)

        except Exception as e:
            error_str = str(e)
            # 政治内容被审查 → 回退到本地规则
            if "Content Exists Risk" in error_str or "400" in error_str:
                print(f"\n    🔒 内容触发 API 审查，切换为本地规则过滤...")
                # 用本地规则过滤本批次的 chunk
                local_filtered = []
                for chunk in batch:
                    is_noise, score = is_likely_noise(chunk["text"])
                    if not is_noise:
                        local_filtered.append(chunk)
                filtered.extend(local_filtered)
                print(f"    本地规则: {len(local_filtered)}/{len(batch)} 块通过")
            else:
                print(f"\n    ⚠ 批次 {batch_start}-{batch_end} 过滤出错: {e}")
                # 非审查错误，用本地规则兜底
                for chunk in batch:
                    is_noise, _ = is_likely_noise(chunk["text"])
                    if not is_noise:
                        filtered.append(chunk)

        progress = min(batch_end, total)
        print(f"    [{progress}/{total}] {len(filtered)} 块通过过滤", end="\r")

    print(f"\n  ✅ {book_name}: {len(filtered)}/{total} 块通过过滤 ({100*len(filtered)//max(total,1)}%)")
    return filtered


# ── 第四步：向量化 + 入库 ──────────────────────────────────────────────

# 全局缓存嵌入模型，避免每本书重复加载
_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        print(f"  🧠 加载本地嵌入模型（首次会下载，约 500MB）...")
        _embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _embedding_model


def build_collection(chroma_path: str):
    """获取或创建 ChromaDB collection"""
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=chroma_path,
        settings=Settings(anonymized_telemetry=False),
    )

    try:
        collection = client.get_collection("philosophy_books")
    except Exception:
        collection = client.create_collection(
            name="philosophy_books",
            metadata={"description": "哲学书籍向量库"},
        )

    return collection


def embed_and_store(
    chunks: list[dict],
    book_name: str,
    collection,
):
    """用本地 sentence-transformers 做向量嵌入，写入 ChromaDB"""
    model = get_embedding_model()

    texts = [c["text"] for c in chunks]
    ids = [
        f"{book_name}_{c['index']}_{hashlib.md5(c['text'].encode()).hexdigest()[:8]}"
        for c in chunks
    ]
    metadatas = [
        {"book": book_name, "chunk_index": c["index"]}
        for c in chunks
    ]

    print(f"  📐 正在嵌入 {len(texts)} 个文本块...")
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    print(f"  ✅ {book_name}: {len(texts)} 块已入库")


# ── 主流程 ─────────────────────────────────────────────────────────────

def ingest_book(filepath: str, collection, use_llm: bool = True) -> str:
    """喂一本书：解析 → 分块 → 过滤 → 入库
    use_llm=False 表示纯本地规则过滤（不调 API，零费用）"""
    book_name, raw_text = parse_book(filepath)
    print(f"\n📄 解析完成: {book_name} ({len(raw_text)} 字符)")

    if len(raw_text.strip()) < 50:
        print(f"  ⚠ {book_name}: 提取的文字太少（可能是扫描版 PDF 且未装 OCR），跳过")
        return book_name

    chunks = chunk_text(raw_text)
    print(f"  ✂ 分块完成: {len(chunks)} 块")

    # 去重
    seen = set()
    unique_chunks = []
    for c in chunks:
        h = hashlib.md5(c["text"].encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique_chunks.append(c)
    if len(unique_chunks) < len(chunks):
        print(f"  🔍 去重: {len(chunks)} → {len(unique_chunks)} 块")

    # 过滤
    if use_llm:
        # 本地规则预过滤：先砍掉明显噪音，减少 LLM 调用量
        rule_filtered = []
        noise_count = 0
        for c in unique_chunks:
            is_noise, score = is_likely_noise(c["text"])
            if is_noise:
                noise_count += 1
            else:
                rule_filtered.append(c)
        if noise_count > 0:
            print(f"  🧹 本地规则预过滤: 砍掉 {noise_count} 块明显噪音")
        # LLM 精细过滤
        if rule_filtered:
            filtered = filter_chunks_llm(rule_filtered, book_name)
        else:
            filtered = []
    else:
        # 纯本地规则过滤（不调 API）
        filtered = filter_chunks_local(unique_chunks, book_name)

    if not filtered:
        print(f"  ⚠ {book_name}: 没有找到哲学内容，跳过")
        return book_name

    # 嵌入 + 入库
    embed_and_store(filtered, book_name, collection)
    return book_name


def main():
    books_dir = Path("data/books")
    chroma_path = str(Path("data/chroma_db").absolute())

    if not books_dir.exists():
        books_dir.mkdir(parents=True)
        print("📁 已创建 data/books 目录，请把 PDF/EPUB 放进去后重新运行")
        return

    book_files = list(books_dir.glob("*.pdf")) + list(books_dir.glob("*.epub"))
    if not book_files:
        print("📁 data/books 里还没有书，请把 PDF/EPUB 丢进去再运行")
        return

    # 命令行参数：--no-llm 表示纯本地规则过滤（不调 API，零费用）
    use_llm = "--no-llm" not in sys.argv
    if not use_llm:
        print("🔄 纯本地规则模式（不调 API）")

    print(f"\n🔍 找到 {len(book_files)} 本书: {[f.name for f in book_files]}")

    collection = build_collection(chroma_path)

    # 查重：跳过已入库的书
    existing_books = set()
    try:
        all_meta = collection.get()["metadatas"]
        for m in all_meta:
            if m and "book" in m:
                existing_books.add(m["book"])
    except Exception:
        pass

    for book_file in book_files:
        book_name = book_file.stem
        if book_name in existing_books:
            print(f"\n⏭ {book_name}: 已入库，跳过")
            continue
        try:
            ingest_book(str(book_file), collection, use_llm=use_llm)
        except Exception as e:
            print(f"\n❌ {book_name} 处理失败: {e}")
            import traceback
            traceback.print_exc()

    count = collection.count()
    print(f"\n🎉 全部完成！向量库共 {count} 个文本块")
    print(f"   下一步: 运行 `python query.py` 开始用哲学思维提问")


if __name__ == "__main__":
    main()
