from __future__ import annotations

import streamlit as st

from rag import (
    CampusRetriever,
    NVIDIA_BASE_URL,
    answer_question,
    load_and_chunk_documents,
    load_config,
)

st.set_page_config(
    page_title="Campus Knowledge Bot",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 Campus Knowledge Bot")
st.caption("A beginner-friendly TF-IDF + NVIDIA NIM RAG chatbot over campus guides and company articles")

st.info(
    "**Data notice:** the library, lab and club documents are **fictional**. "
    "The Google, Microsoft, Nvidia, SpaceX and Tesla files are Wikipedia-style text and may be out of date."
)

@st.cache_resource(show_spinner="Indexing documents...")
def build_index():
    """Load, chunk and index once; reuse on every Streamlit rerun."""
    loaded, files = load_and_chunk_documents("knowledge")
    return loaded, files, CampusRetriever(loaded)


config = load_config()
chunks, loaded_files, retriever = build_index()

with st.sidebar:
    st.header("Configuration")
    top_k = st.slider("Passages to retrieve (top-k)", 1, 8, 4)

    if config.api_key:
        st.success("Mode: NVIDIA LLM + Retrieval")
    else:
        st.warning("Mode: Retrieval-only demo (no NVIDIA_API_KEY)")

    selected_model = st.text_input(
        "NVIDIA Model ID",
        value=config.model,
        help=f"Configurable model served via {NVIDIA_BASE_URL}",
    )

    st.divider()
    st.subheader("Knowledge Base")
    if loaded_files:
        st.write(f"Loaded **{len(loaded_files)}** files (**{len(chunks)}** chunks):")
        for fname in loaded_files:
            st.markdown(f"- `{fname}`")
    else:
        st.error("No `.md` or `.txt` files found in `knowledge/`.")

    st.divider()
    st.subheader("Try Asking")
    st.markdown(
        "- *When is the library open on Saturday?*\n"
        "- *How many books can I borrow and for how long?*\n"
        "- *How do I book the CSE lab?*\n"
        "- *When and where does Coding Club meet?*\n"
        "- *Who founded Google and when?*\n"
        "- *Where is SpaceX headquartered?*\n"
        "- *Who is the CEO of Microsoft?*\n"
        "- *What are the hostel curfew hours?* *(tests abstention)*"
    )

if not loaded_files:
    st.error(
        "The `knowledge/` folder is missing or has no readable documents. "
        "Add `.md` or `.txt` files inside `knowledge/` and refresh."
    )

with st.form("question_form"):
    question = st.text_input(
        "Ask a question about the documents:",
        placeholder="e.g., When was Nvidia founded?",
    )
    submitted = st.form_submit_button("Ask Bot", type="primary")

if submitted:
    result = answer_question(
        question=question,
        retriever=retriever,
        api_key=config.api_key,
        model=selected_model,
        top_k=top_k,
    )

    if result.mode == "empty_question":
        st.warning(result.answer)
    elif result.mode == "no_documents":
        st.error(result.answer)
    elif result.mode == "retrieval_only":
        st.warning(
            "**Retrieval-only demo:** `NVIDIA_API_KEY` is not set, so no LLM answer was generated "
            "and nothing was invented. Showing top matching document chunks instead."
        )
    elif result.mode == "api_error":
        st.error(f"**Could not generate LLM answer:** {result.error_message}")
        st.info("You can still inspect the locally retrieved chunks below.")
    elif result.mode == "abstained":
        st.subheader("Answer")
        st.info(result.answer)
    elif result.mode == "answered":
        st.subheader("Answer")
        st.write(result.answer)

    if result.citations:
        citation_badges = " ".join(f"`{name}`" for name in result.citations)
        st.markdown(f"**Cited Files:** {citation_badges}")

    if result.mode in {"retrieval_only", "api_error", "answered"}:
        st.subheader(f"Retrieved Evidence (top {top_k} chunks)")
        if not result.retrieved:
            st.write("No matching chunks found in the knowledge base (similarity score = 0).")
        else:
            for idx, item in enumerate(result.retrieved, start=1):
                label = (
                    f"#{idx} — {item.chunk.filename} "
                    f"(cosine similarity: {item.score:.3f})"
                )
                with st.expander(label, expanded=True):
                    st.markdown(item.chunk.text)
