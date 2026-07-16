"""
philosopher-agent — 哲学思考分析
用法：
  python query.py                    # 交互模式，连续提问
  python query.py "你的问题"          # 单次提问
  python query.py --preview          # 预览当前库中有哪些书
"""

import sys
from pathlib import Path
from dotenv import load_dotenv

# Windows GBK 编码修复
sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()


# ── 工具 ─────────────────────────────────────────────────────────────────

def _extract_response_text(response) -> str:
    """安全提取 API 回复文本，兼容 thinking block"""
    for block in response.content:
        if hasattr(block, "text"):
            return block.text
    return response.content[0].text if hasattr(response.content[0], "text") else ""


# ── 检索 ────────────────────────────────────────────────────────────────

# 全局缓存嵌入模型，避免每次查询重复加载
_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        print(f"  🧠 加载本地嵌入模型...")
        _embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _embedding_model


def load_collection(chroma_path: str):
    """加载 ChromaDB collection"""
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=chroma_path,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_collection("philosophy_books")


def embed_query(query: str):
    """把用户问题转成向量（复用缓存的模型）"""
    model = get_embedding_model()
    return model.encode(query).tolist()


def retrieve(query: str, collection, top_k: int = 10) -> list[dict]:
    """检索与问题最相关的哲学段落"""
    query_embedding = embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )):
        passages.append({
            "rank": i + 1,
            "book": meta.get("book", "未知"),
            "text": doc,
            "relevance": round(1 - dist, 3),  # 距离转相似度，方便看
        })

    return passages


# ── 分析 Prompt ─────────────────────────────────────────────────────────

def build_analysis_prompt(question: str, passages: list[dict]) -> tuple[str, str]:
    """
    构造 system prompt 和 user prompt。
    system prompt 要求 Claude 内化检索到的哲学框架来分析；
    user prompt 放具体问题和参考段落。
    这样 Claude 不是在"摘录"，而是在"用那种思维方式思考"。
    """
    # 按书分组整理段落
    books = {}
    for p in passages:
        book = p["book"]
        if book not in books:
            books[book] = []
        books[book].append(p)

    # 构建参考材料
    reference_sections = []
    for book_name, book_passages in books.items():
        ref = f"## 《{book_name}》\n\n"
        for p in book_passages:
            ref += f"（相关度: {p['relevance']}）\n{p['text']}\n\n"
        reference_sections.append(ref)

    reference_text = "\n---\n".join(reference_sections)

    system_prompt = f"""你是哲学家思考引擎。你已精读并内化了以下书籍的全部哲学内容和思维模式。

在回答用户问题时，你必须：

1. **用书中的哲学框架进行思考**——不是引用原文堆砌，而是真正用作者的思维模式来分析问题。就像你已经被这些书籍"重塑"了思维方式。

2. **分析时要体现哲学深度**：
   - 拆解问题中的核心概念
   - 审视隐含的前提假设
   - 从多个哲学角度审视
   - 推进论证层次，每一层比上一层更深
   - 如果有悖论或张力，坦诚面对而非回避

3. **诚实标注来源**：当你明显借助了某本书的思维框架或概念时，用 "（↗《书名》）"标注，让读者知道这个想法脱胎于哪里。但不是在每个句子后面机械引用——只有真正借用了该书的独特洞见时才标。

4. **不要"客观介绍"这些书说了什么**——你是思考者，不是书评人。直接给出你的分析，这些书是你的思维工具箱，不是你要介绍的对象。

5. **允许超越书中内容**：如果问题涉及书中没涵盖的领域，可以在书中思维模式的基础上进行合理延伸，但要明确说明延伸的部分。

## 你内化了的哲学书籍及核心要旨

{reference_text}

## 回答指南

- 用中文回答（除非问题本身是其他语言）
- 先直指核心，再层层展开
- 避免学究腔——哲学家思考问题，不是在写论文摘要
- 如果问题本身有问题（概念混淆、伪问题等），先指出问题再分析"""

    user_prompt = f"请用你所内化了的哲学思维来分析以下问题：\n\n{question}"

    return system_prompt, user_prompt


# ── 调用 API 分析 ───────────────────────────────────────────────────────

def analyze(question: str, passages: list[dict], model: str = "claude-sonnet-5-20250601"):
    """调用 Claude API 进行分析"""
    from anthropic import Anthropic

    client = Anthropic()
    system_prompt, user_prompt = build_analysis_prompt(question, passages)

    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=system_prompt,
        messages=[
            {"role": "user", "content": user_prompt}
        ],
    )

    return _extract_response_text(response)


# ── 交互界面 ────────────────────────────────────────────────────────────

def interactive_loop(collection, model: str):
    """交互式连续提问"""
    print("""
╔══════════════════════════════════════════════════╗
║          🧠 Philosopher Agent                   ║
║   用你所喂书籍的哲学思维来分析与思考              ║
║                                                 ║
║   输入问题开始 | /model 切换模型 | /quit 退出     ║
╚══════════════════════════════════════════════════╝
""")

    while True:
        try:
            question = input("\n💭 你的问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见")
            break

        if not question:
            continue

        if question == "/quit":
            print("👋 再见")
            break

        if question == "/model":
            print(f"   当前模型: {model}")
            print("   可用: claude-opus-4-8-20250805, claude-sonnet-5-20250601, claude-haiku-4-5-20251001")
            new_model = input("   切换为: ").strip()
            if new_model:
                model = new_model
                print(f"   ✅ 已切换为 {model}")
            continue

        # 检索
        print(f"\n🔍 正在从 {collection.count()} 个哲学片段中检索...")
        passages = retrieve(question, collection)
        if not passages:
            print("   ⚠ 未找到相关内容，请先喂书 (python ingest.py)")
            continue

        # 显示检索到的来源
        books_found = set(p["book"] for p in passages)
        print(f"   📚 命中 {len(passages)} 个相关片段，来自: {', '.join(books_found)}")

        # 分析
        print(f"\n🧠 正在用哲学思维分析...\n")
        print("─" * 70)

        answer = analyze(question, passages, model=model)
        print(answer)
        print("─" * 70)


def main():
    chroma_path = str(Path("data/chroma_db").absolute())

    # 检查向量库是否存在
    if not Path(chroma_path).exists():
        print("⚠ 向量数据库不存在，请先运行 python ingest.py 喂书")
        return

    collection = load_collection(chroma_path)
    book_count = len(set(
        m.get("book", "未知")
        for m in collection.get()["metadatas"]
        if m
    ))
    print(f"📚 已加载向量库: {collection.count()} 个哲学片段，来自 {book_count} 本书")

    model = "claude-sonnet-5-20250601"

    # 命令行参数
    if len(sys.argv) > 1:
        if sys.argv[1] == "--preview":
            # 预览库中内容
            data = collection.get(include=["metadatas", "documents"])
            books = {}
            for meta, doc in zip(data["metadatas"], data["documents"]):
                book = meta.get("book", "未知")
                if book not in books:
                    books[book] = 0
                books[book] += 1
            print("\n📚 向量库内容:\n")
            for book, count in sorted(books.items()):
                print(f"   《{book}》: {count} 个片段")
            print()
            return
        else:
            # 单次提问
            question = " ".join(sys.argv[1:])
            print(f"\n💭 问题: {question}\n")
            passages = retrieve(question, collection)
            books_found = set(p["book"] for p in passages)
            print(f"🔍 命中 {len(passages)} 个相关片段，来自: {', '.join(books_found)}\n")
            print("─" * 70)
            answer = analyze(question, passages, model=model)
            print(answer)
            print("─" * 70)
    else:
        # 交互模式
        interactive_loop(collection, model)


if __name__ == "__main__":
    main()
