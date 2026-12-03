from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "meta/llama-3.1-8b-instruct"


@dataclass(frozen=True)
class AppConfig:
    api_key: str
    model: str


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    filename: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: TextChunk
    score: float


@dataclass(frozen=True)
class AnswerResult:
    mode: str  # "answered", "retrieval_only", "abstained", "empty_question", "no_documents", "api_error"
    answer: str
    retrieved: list[RetrievedChunk]
    citations: list[str]
    error_message: str = ""


def _read_setting(key: str, default: str = "") -> str:
    """Read a setting from environment/.env first, then Streamlit secrets."""
    env_value = os.getenv(key, "").strip()
    if env_value:
        return env_value

    try:
        import streamlit as st

        if key in st.secrets:
            secret_value = str(st.secrets[key]).strip()
            if secret_value:
                return secret_value
    except Exception:
        # Running outside Streamlit (e.g. pytest) or no secrets.toml exists.
        pass

    return default


def load_config() -> AppConfig:
    """Load NVIDIA credentials and model ID from .env or Streamlit secrets."""
    load_dotenv()
    api_key = _read_setting("NVIDIA_API_KEY", "")
    model = _read_setting("NVIDIA_MODEL", DEFAULT_NVIDIA_MODEL)
    return AppConfig(api_key=api_key, model=model or DEFAULT_NVIDIA_MODEL)


# Headings after which Wikipedia-style text is only references/links, not facts.
_TAIL_HEADINGS = {"See also", "Notes", "Footnotes", "References", "Sources",
                  "Citations", "Further reading", "External links"}


def clean_text(text: str) -> str:
    """Clean Wikipedia-style text: drop reference sections, [12] marks and URLs."""
    kept: list[str] = []
    for line in text.splitlines():
        if line.strip() in _TAIL_HEADINGS and len(kept) > 40:
            break  # everything after this is references/links
        kept.append(line)
    text = "\n".join(kept)
    text = re.sub(r"\[(?:\d{1,3}|[a-z])\]", "", text)      # [23] and [a]
    text = re.sub(r"\(?https?://\S+\)?", "", text)          # URLs
    text = re.sub(r"[ \t]{2,}", " ", text)                   # repeated spaces
    return text


def _split_long_block(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split an oversized paragraph on word boundaries with slight overlap."""
    if len(text) <= max_chars:
        return [text]

    words = text.split()
    pieces: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        added_len = len(word) + (1 if current_words else 0)
        if current_words and current_len + added_len > max_chars:
            piece = " ".join(current_words)
            pieces.append(piece)

            # Keep trailing words roughly up to `overlap` characters for continuity.
            overlap_words: list[str] = []
            overlap_len = 0
            for prev_word in reversed(current_words):
                next_len = overlap_len + len(prev_word) + (1 if overlap_words else 0)
                if next_len > overlap:
                    break
                overlap_words.insert(0, prev_word)
                overlap_len = next_len

            current_words = overlap_words + [word]
            current_len = len(" ".join(current_words))
        else:
            current_words.append(word)
            current_len += added_len

    if current_words:
        pieces.append(" ".join(current_words))

    return pieces


def split_text_into_chunks(
    text: str,
    filename: str,
    max_chars: int = 900,
    overlap: int = 150,
    pack: bool = False,
) -> list[TextChunk]:
    """Split markdown/plain text into clean, section-aware chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []

    raw_blocks = [block.strip() for block in cleaned.split("\n\n") if block.strip()]

    # Attach standalone markdown headings (e.g. "## Section") to the next paragraph.
    merged_blocks: list[str] = []
    pending_heading: list[str] = []
    for block in raw_blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        is_heading_only = all(line.startswith("#") or line.startswith(">") for line in lines)
        if is_heading_only:
            pending_heading.append(block)
        else:
            if pending_heading:
                merged_blocks.append("\n".join(pending_heading) + "\n" + block)
                pending_heading.clear()
            else:
                merged_blocks.append(block)

    if pending_heading:
        if merged_blocks:
            merged_blocks[-1] += "\n" + "\n".join(pending_heading)
        else:
            merged_blocks.append("\n".join(pending_heading))

    if pack:
        # Long plain-text articles: merge short neighbouring blocks into
        # chunks of about max_chars so tiny fragments don't win on one word.
        packed: list[str] = []
        current = ""
        for block in merged_blocks:
            if current and len(current) + len(block) + 1 > max_chars:
                packed.append(current)
                current = block
            else:
                current = f"{current}\n{block}" if current else block
        if current:
            packed.append(current)
        merged_blocks = packed

    chunks: list[TextChunk] = []
    chunk_num = 1
    for block in merged_blocks:
        for piece in _split_long_block(block, max_chars=max_chars, overlap=overlap):
            chunks.append(
                TextChunk(
                    chunk_id=f"{filename}#chunk-{chunk_num}",
                    filename=filename,
                    text=piece,
                )
            )
            chunk_num += 1

    return chunks


def load_and_chunk_documents(
    knowledge_dir: str | Path = "knowledge",
    max_chars: int = 900,
    overlap: int = 150,
) -> tuple[list[TextChunk], list[str]]:
    """Load .md and .txt files safely. Returns (chunks, loaded_filenames)."""
    base_path = Path(knowledge_dir)
    if not base_path.exists() or not base_path.is_dir():
        return [], []

    file_paths = sorted(
        path
        for path in base_path.iterdir()
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}
    )

    all_chunks: list[TextChunk] = []
    loaded_files: list[str] = []

    for file_path in file_paths:
        try:
            content = file_path.read_text(encoding="utf-8")
        except OSError:
            continue

        is_article = file_path.suffix.lower() == ".txt"
        if is_article:
            content = clean_text(content)
        file_chunks = split_text_into_chunks(
            content,
            filename=file_path.name,
            max_chars=max_chars,
            overlap=overlap,
            pack=is_article,
        )
        if file_chunks:
            all_chunks.extend(file_chunks)
            loaded_files.append(file_path.name)

    return all_chunks, loaded_files


class CampusRetriever:
    """TF-IDF + cosine similarity retriever over campus document chunks."""

    def __init__(self, chunks: list[TextChunk]) -> None:
        self.chunks = chunks
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None

        if chunks:
            corpus = [chunk.text for chunk in chunks]
            try:
                vectorizer = TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,  # repeated words count for less
                    token_pattern=r"(?u)\b\w+\b",
                )
                matrix = vectorizer.fit_transform(corpus)
            except ValueError:
                # Fallback if documents contain only stop words.
                vectorizer = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
                matrix = vectorizer.fit_transform(corpus)

            self.vectorizer = vectorizer
            self.tfidf_matrix = matrix

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return up to top_k chunks ordered by descending cosine similarity."""
        cleaned_query = (query or "").strip()
        if not cleaned_query or not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        query_vector = self.vectorizer.transform([cleaned_query])
        scores = cosine_similarity(query_vector, self.tfidf_matrix)[0].tolist()

        scored_chunks = [
            RetrievedChunk(chunk=chunk, score=float(score))
            for chunk, score in zip(self.chunks, scores)
            if score > 0.0
        ]
        scored_chunks.sort(key=lambda item: item.score, reverse=True)
        return scored_chunks[:top_k]


def _extract_citations(retrieved: list[RetrievedChunk]) -> list[str]:
    """Preserve order while returning unique filenames from retrieved chunks."""
    seen: set[str] = set()
    citations: list[str] = []
    for item in retrieved:
        if item.chunk.filename not in seen:
            seen.add(item.chunk.filename)
            citations.append(item.chunk.filename)
    return citations


def _build_prompt(question: str, retrieved: list[RetrievedChunk]) -> list[dict[str, str]]:
    """Construct strict evidence-only messages for the chat model."""
    context_blocks = [
        f"[Source: {item.chunk.filename} | Similarity: {item.score:.3f}]\n{item.chunk.text}"
        for item in retrieved
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are Knowledge Bot, a helpful assistant that answers from a small document collection "
        "(fictional campus guides and Wikipedia-style articles on Google, Microsoft, Nvidia, SpaceX and Tesla).\n"
        "Answer the student's question ONLY using the provided context snippets.\n"
        "Rules:\n"
        "1. Do NOT use outside knowledge or guess missing details.\n"
        "2. Always cite the exact filename(s) in square brackets, like [library.md] or [tesla.txt].\n"
        "3. If the provided context does not contain enough information to answer, clearly abstain "
        "by saying: \"I don't have enough information in the provided documents to answer that.\""
    )

    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Student Question: {question}\n\n"
        "Provide a clear, concise answer grounded strictly in the context above."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def answer_question(
    question: str,
    retriever: CampusRetriever,
    api_key: str = "",
    model: str = DEFAULT_NVIDIA_MODEL,
    top_k: int = 3,
) -> AnswerResult:
    """Run the full RAG pipeline with safe fallbacks and error handling."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        return AnswerResult(
            mode="empty_question",
            answer="Please enter a question so I can search the campus documents.",
            retrieved=[],
            citations=[],
        )

    if not retriever.chunks:
        return AnswerResult(
            mode="no_documents",
            answer="No campus documents were found. Please add .md or .txt files inside the knowledge/ folder.",
            retrieved=[],
            citations=[],
        )

    retrieved = retriever.retrieve(cleaned_question, top_k=top_k)
    citations = _extract_citations(retrieved)

    if not api_key.strip():
        return AnswerResult(
            mode="retrieval_only",
            answer="",
            retrieved=retrieved,
            citations=citations,
        )

    if not retrieved:
        return AnswerResult(
            mode="abstained",
            answer=(
                "I couldn't find matching evidence in the documents for that question, "
                "so I won't guess an answer."
            ),
            retrieved=[],
            citations=[],
        )

    try:
        client = OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=api_key.strip(),
            timeout=30.0,
        )
        reply = ""
        # Reasoning-style models can spend a small token budget on hidden
        # thinking and return empty content, so give them room and retry once.
        for max_tokens in (1500, 3000):
            completion = client.chat.completions.create(
                model=model.strip() or DEFAULT_NVIDIA_MODEL,
                messages=_build_prompt(cleaned_question, retrieved),
                temperature=0.1,
                max_tokens=max_tokens,
            )
            reply = (completion.choices[0].message.content or "").strip()
            if reply:
                break
        if not reply:
            reply = "The model returned an empty response. Please review the retrieved sources below."

        return AnswerResult(
            mode="answered",
            answer=reply,
            retrieved=retrieved,
            citations=citations,
        )
    except AuthenticationError:
        return AnswerResult(
            mode="api_error",
            answer="",
            retrieved=retrieved,
            citations=citations,
            error_message="Invalid NVIDIA API key. Please check NVIDIA_API_KEY in your .env or Streamlit secrets.",
        )
    except RateLimitError:
        return AnswerResult(
            mode="api_error",
            answer="",
            retrieved=retrieved,
            citations=citations,
            error_message="NVIDIA API rate limit reached. Please wait a moment and try again.",
        )
    except APITimeoutError:
        return AnswerResult(
            mode="api_error",
            answer="",
            retrieved=retrieved,
            citations=citations,
            error_message="The NVIDIA API request timed out. Please try again.",
        )
    except APIConnectionError:
        return AnswerResult(
            mode="api_error",
            answer="",
            retrieved=retrieved,
            citations=citations,
            error_message="Could not connect to https://integrate.api.nvidia.com/v1. Check your internet connection.",
        )
    except APIStatusError as exc:
        return AnswerResult(
            mode="api_error",
            answer="",
            retrieved=retrieved,
            citations=citations,
            error_message=f"NVIDIA API returned an error (status {exc.status_code}). Check your model ID '{model}'.",
        )
    except OpenAIError as exc:
        return AnswerResult(
            mode="api_error",
            answer="",
            retrieved=retrieved,
            citations=citations,
            error_message=f"API client error: {exc}",
        )
    except Exception as exc:
        return AnswerResult(
            mode="api_error",
            answer="",
            retrieved=retrieved,
            citations=citations,
            error_message=f"Unexpected error while calling the NVIDIA model: {exc}",
        )
