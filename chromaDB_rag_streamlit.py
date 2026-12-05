import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# streamlit 설정
# =========================
load_dotenv()
TEXT_EXT = {".txt", ".md", ".csv", ".json", ".jsonl", ".py", ".log", ".html", ".xml", ".yaml", ".yml"}
ALL_EXT = TEXT_EXT | {".pdf"}          # pdf는 pypdf 필요
st.set_page_config(page_title="RAG", page_icon="📂", layout="wide")
st.title("📂 RAG : 저장된 학칙파일에 근거하여 답변")
SYSTEM_PROMPT = (
    "한양여자대학교의 학칙 규정에 대한 내용입니다. (입력 후 Ctrl+Enter 또는 입력창 밖을 클릭)"
)

# =========================
# 0) 설정
# =========================
EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR      = "C:\\Users\\ghkd4\\OneDrive\\바탕 화면\\mychroma"  # chromadb PersistentClient 경로
COLLECTION_NAME  = "HYWU-RuleDocuments"     # 기존 컬렉션 이름
TOP_K            = 3

# =========================
# streamlit 사이드바 : LLM 설정
# =========================
with st.sidebar:
    st.header(">>> LLM 설정 <<<")
    api_key = st.text_input("API Key", value=os.environ.get("OPENAI_API_KEY", ""), type="password")
    base_url = st.text_input("Base URL (선택, OpenAI 호환 서버용)", value=os.environ.get("OPENAI_BASE_URL", "https://factchat-cloud.mindlogic.ai/v1/gateway"))
    LLM_MODEL = st.text_input("Model", value="gpt-5.5")
    temperature = st.slider("temperature", 0.0, 1.0, 0.0, 0.1)

# =========================
# streamlit STEP 1. Query : 질문 입력 (user prompt)
# =========================
st.header("STEP 1. 질문 입력 [Query]")
question = st.text_area(
    "질문 (user prompt)", key="question", height=100,
    placeholder=SYSTEM_PROMPT,
)
if not question.strip():
    st.info("질문을 먼저 입력하세요.")
    st.stop()

# =========================
# 1) HuggingFace 임베딩 모델 로드
#    (기존 인덱스 생성 시 사용한 모델과 반드시 동일해야 함)
# =========================
with st.spinner("임베딩 모델 로딩 중..."):
    import torch
    import chromadb
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    embed_model.eval()

def embed_text(text: str) -> list[float]:
    """텍스트 1개 -> 임베딩 벡터 (기존 방식 그대로: last_hidden_state mean pooling)"""
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()          # chromadb는 list[float]를 받음

# =========================
# 2) 기존 ChromaDB 컬렉션 로드 (langchain 없이 chromadb 직접 사용)
# =========================
with st.spinner("ChromaDB 불러오는 중..."):
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = chroma_client.get_collection(name=COLLECTION_NAME)

# =========================
# 3) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],   # 직접 임베딩해서 전달
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    # result의 각 값은 "쿼리 개수" 만큼의 이중 리스트 -> [0]만 사용
    docs = []
    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append({"id": doc_id, "content": text, "metadata": meta, "distance": dist})
    return docs

# =========================
# streamlit STEP 2. Generate : LLM 호출
# =========================
st.header("STEP 2. 답변 생성  [Generate]")
if not api_key:
    st.error("API Key를 입력하세요.")
else:
    try:
        docs = retrieve(question)
        context = "\n".join(d["content"] for d in docs)
        # (2) 프롬프트 구성 : system(지침) + user(질문/컨텍스트)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
        ]
        client = OpenAI(api_key=api_key, base_url=base_url or None)
        with st.spinner("LLM 호출 중..."):
            resp = client.chat.completions.create(model=LLM_MODEL, messages=messages, temperature=temperature)
        st.session_state["answer"] = resp.choices[0].message.content
        u = resp.usage
        st.session_state["usage"] = f"input={u.prompt_tokens}, output={u.completion_tokens}, total={u.total_tokens}"
    except Exception as e:
        st.error(f"LLM 호출 실패: {e}")

if "answer" in st.session_state:
    st.subheader("💬 답변")
    st.markdown(st.session_state["answer"])
    st.caption(f"tokens: {st.session_state.get('usage', '')}")