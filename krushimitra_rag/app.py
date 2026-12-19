"""KrushiMitra AI - Streamlit chat application.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import (  # noqa: E402
    ConfigError,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    GEMINI_API_KEY,
    require_api_key,
)
from app.rag_chain import RAGChainError, answer_question  # noqa: E402
from app.vector_store import VectorStoreError, collection_count  # noqa: E402

SAMPLE_QUESTIONS = [
    "माती परीक्षण का करावे?",
    "मातीचा pH पिकांसाठी का महत्त्वाचा आहे?",
    "NPK म्हणजे काय?",
    "ठिबक सिंचनाचे फायदे काय आहेत?",
    "बीजप्रक्रिया म्हणजे काय?",
    "Integrated Pest Management म्हणजे काय?",
    "पिकांची फेरपालट का करावी?",
    "सेंद्रिय खतांचा उपयोग काय आहे?",
    "पीक काढणीनंतर कोणती काळजी घ्यावी?",
    "शेतीचा खर्च कसा track करावा?",
]

st.set_page_config(
    page_title="KrushiMitra AI",
    page_icon="🌾",
    layout="wide",
)


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[dict]: role, content, sources, chunks
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def _rebuild_knowledge_base() -> None:
    """Re-run the indexing pipeline from within the Streamlit process."""
    from app.chunker import build_chunks, clean_text, load_document
    from app.config import CHUNK_OVERLAP, CHUNK_SIZE, KNOWLEDGE_BASE_PATH
    from app.embeddings import embed_chunks
    from app.vector_store import upsert_chunks

    with st.spinner("Rebuilding knowledge base (loading, chunking, embedding, indexing)..."):
        raw_text = load_document(KNOWLEDGE_BASE_PATH)
        cleaned = clean_text(raw_text)
        chunks = build_chunks(
            cleaned,
            source=KNOWLEDGE_BASE_PATH.name,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        vectors = embed_chunks(chunks)
        count = upsert_chunks(chunks, vectors)
    st.success(f"Knowledge base rebuilt: {count} chunks indexed.")


def _render_sidebar() -> tuple[int, float]:
    with st.sidebar:
        st.markdown("## 🌾 KrushiMitra AI")
        st.caption("AI Agricultural Knowledge Assistant")
        st.divider()

        st.markdown("### Knowledge Base Status")
        try:
            count = collection_count()
        except VectorStoreError:
            count = 0

        if count > 0:
            st.success(f"✅ {count} chunks indexed")
        else:
            st.warning("⚠️ Knowledge base not indexed yet")

        if not GEMINI_API_KEY:
            st.error("❌ GEMINI_API_KEY is not set. See .env.example.")

        st.divider()
        st.markdown("### Settings")
        top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=10, value=DEFAULT_TOP_K)
        temperature = st.slider(
            "Temperature", min_value=0.0, max_value=1.0, value=DEFAULT_TEMPERATURE, step=0.05
        )

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🔄 Rebuild KB", use_container_width=True):
                try:
                    require_api_key()
                    _rebuild_knowledge_base()
                except ConfigError as exc:
                    st.error(str(exc))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Failed to rebuild knowledge base: {exc}")
        with col_b:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        st.divider()
        st.markdown("### Sample Questions")
        for q in SAMPLE_QUESTIONS:
            if st.button(q, key=f"sample_{q}", use_container_width=True):
                st.session_state.pending_question = q

    return top_k, temperature


def _render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            src_lines = [
                f"- **{s['section']}** (`{s['chunk_id']}`) — {s['source']}"
                for s in msg["sources"]
            ]
            st.markdown("**Sources:**\n" + "\n".join(src_lines))
        if msg["role"] == "assistant" and msg.get("chunks"):
            with st.expander("🔍 Retrieved chunks (debug view)"):
                for c in msg["chunks"]:
                    st.markdown(
                        f"**{c['section']}** — `{c['chunk_id']}` — "
                        f"relevance: `{c['relevance_score']}`"
                    )
                    st.text(c["text"])
                    st.markdown("---")


def _handle_question(question: str, top_k: int, temperature: float) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching agricultural knowledge base..."):
            try:
                require_api_key()
                response = answer_question(question, top_k=top_k, temperature=temperature)
                st.markdown(response.answer)
                if response.sources:
                    src_lines = [
                        f"- **{s['section']}** (`{s['chunk_id']}`) — {s['source']}"
                        for s in response.sources
                    ]
                    st.markdown("**Sources:**\n" + "\n".join(src_lines))
                if response.retrieved_chunks:
                    with st.expander("🔍 Retrieved chunks (debug view)"):
                        for c in response.retrieved_chunks:
                            st.markdown(
                                f"**{c['section']}** — `{c['chunk_id']}` — "
                                f"relevance: `{c['relevance_score']}`"
                            )
                            st.text(c["text"])
                            st.markdown("---")
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "sources": response.sources,
                        "chunks": response.retrieved_chunks,
                    }
                )
            except ConfigError as exc:
                st.error(str(exc))
            except (RAGChainError, VectorStoreError) as exc:
                st.error(f"⚠️ {exc}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"⚠️ Unexpected error: {exc}")


def main() -> None:
    _init_state()
    top_k, temperature = _render_sidebar()

    st.title("🌾 KrushiMitra AI")
    st.caption("Ask questions about agriculture using the indexed knowledge base.")

    for msg in st.session_state.messages:
        _render_message(msg)

    pending = st.session_state.pending_question
    if pending:
        st.session_state.pending_question = None
        _handle_question(pending, top_k, temperature)

    user_input = st.chat_input("Ask KrushiMitra AI about agriculture... (मराठी किंवा English)")
    if user_input:
        _handle_question(user_input, top_k, temperature)


if __name__ == "__main__":
    main()
