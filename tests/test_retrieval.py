from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag import CampusRetriever, load_and_chunk_documents

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"


def test_retrieve_library_borrowing_rules() -> None:
    chunks, files = load_and_chunk_documents(KNOWLEDGE_DIR)
    assert "library.md" in files

    retriever = CampusRetriever(chunks)
    results = retriever.retrieve("How many books can I borrow from the library and for how many days?", top_k=3)

    assert 1 <= len(results) <= 3
    assert results[0].chunk.filename == "library.md"
    combined_text = " ".join(item.chunk.text for item in results)
    assert "3 books" in combined_text
    assert "14 days" in combined_text


def test_retrieve_coding_club_schedule() -> None:
    chunks, files = load_and_chunk_documents(KNOWLEDGE_DIR)
    assert "clubs.md" in files

    retriever = CampusRetriever(chunks)
    results = retriever.retrieve("When and where does the Coding Club meet?", top_k=3)

    assert 1 <= len(results) <= 3
    assert results[0].chunk.filename == "clubs.md"
    assert "Thursday" in results[0].chunk.text
    assert "Lab 2" in results[0].chunk.text


def test_empty_query_and_missing_knowledge_directory(tmp_path: Path) -> None:
    chunks, _ = load_and_chunk_documents(KNOWLEDGE_DIR)
    retriever = CampusRetriever(chunks)

    # Empty or whitespace-only queries should safely return no results.
    assert retriever.retrieve("") == []
    assert retriever.retrieve("   \n\t ") == []

    # Missing knowledge directory should not crash and should return empty results.
    missing_dir = tmp_path / "does_not_exist"
    missing_chunks, missing_files = load_and_chunk_documents(missing_dir)
    assert missing_chunks == []
    assert missing_files == []

    empty_retriever = CampusRetriever(missing_chunks)
    assert empty_retriever.retrieve("library hours") == []


def _top_texts(question: str, top_k: int = 4) -> str:
    chunks, _ = load_and_chunk_documents(KNOWLEDGE_DIR)
    results = CampusRetriever(chunks).retrieve(question, top_k=top_k)
    return " ".join(item.chunk.text for item in results)


def test_company_articles_are_loaded_and_cleaned() -> None:
    chunks, files = load_and_chunk_documents(KNOWLEDGE_DIR)
    for name in ("google.txt", "microsoft.txt", "nvidia.txt", "spacex.txt", "tesla.txt"):
        assert name in files
    all_text = " ".join(c.text for c in chunks if c.filename.endswith(".txt"))
    assert "https://" not in all_text  # URLs and reference lists are stripped


def test_company_questions_find_the_answer() -> None:
    assert "Satya Nadella" in _top_texts("Who is the CEO of Microsoft?")
    assert "Jensen Huang" in _top_texts("When was Nvidia founded and by whom?")
    assert "Starbase" in _top_texts("Where is SpaceX headquartered?")
    assert "Austin" in _top_texts("Where is Tesla headquartered?")
