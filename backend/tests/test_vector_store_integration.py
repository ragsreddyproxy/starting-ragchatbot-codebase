"""VectorStore against a real ChromaDB in a temp folder, with the real
embedding model. Slower than the unit tests; never calls Claude."""
import pytest

from models import Course, CourseChunk, Lesson
from vector_store import VectorStore

pytestmark = pytest.mark.integration

MCP_TITLE = "MCP: Build Rich-Context AI Apps with Anthropic"
RAG_TITLE = "Retrieval Augmented Generation Fundamentals"


def course(title, link, lessons):
    return Course(
        title=title,
        course_link=link,
        instructor="Someone",
        lessons=[Lesson(lesson_number=n, title=f"Lesson {n}", lesson_link=l) for n, l in lessons],
    )


def chunks(title, items):
    return [
        CourseChunk(content=text, course_title=title, lesson_number=lesson, chunk_index=i)
        for i, (lesson, text) in enumerate(items)
    ]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    store = VectorStore(str(tmp_path_factory.mktemp("chroma")), "all-MiniLM-L6-v2", max_results=3)
    store.add_course_metadata(course(MCP_TITLE, "https://ex/mcp", [(1, "https://ex/mcp/1"), (2, None)]))
    store.add_course_content(chunks(MCP_TITLE, [
        (1, "MCP servers expose tools, resources and prompts to clients."),
        (2, "An MCP client connects to a server over stdio transport."),
    ]))
    store.add_course_metadata(course(RAG_TITLE, "https://ex/rag", [(1, "https://ex/rag/1")]))
    store.add_course_content(chunks(RAG_TITLE, [
        (1, "Retrieval finds relevant documents using vector embeddings before generation."),
    ]))
    return store


def test_catalog_counts_and_titles(store):
    assert store.get_course_count() == 2
    assert sorted(store.get_existing_course_titles()) == sorted([MCP_TITLE, RAG_TITLE])


@pytest.mark.parametrize("fuzzy, expected", [("MCP", MCP_TITLE), ("retrieval augmented", RAG_TITLE)])
def test_resolves_fuzzy_course_name(store, fuzzy, expected):
    assert store._resolve_course_name(fuzzy) == expected


def test_unfiltered_search_ranks_relevant_chunk_first(store):
    results = store.search("vector embeddings for retrieval")
    assert results.error is None
    assert results.metadata[0]["course_title"] == RAG_TITLE


def test_search_filtered_by_course(store):
    results = store.search("documents", course_name="MCP")
    assert results.metadata and all(m["course_title"] == MCP_TITLE for m in results.metadata)


def test_search_filtered_by_lesson(store):
    results = store.search("anything", lesson_number=2)
    assert [m["lesson_number"] for m in results.metadata] == [2]


def test_search_filtered_by_course_and_lesson(store):
    results = store.search("tools", course_name="MCP", lesson_number=1)
    assert results.documents == ["MCP servers expose tools, resources and prompts to clients."]


def test_search_limit(store):
    assert len(store.search("anything", limit=1).documents) == 1


def test_links(store):
    assert store.get_course_link(MCP_TITLE) == "https://ex/mcp"
    assert store.get_lesson_link(MCP_TITLE, 1) == "https://ex/mcp/1"
    assert store.get_lesson_link(MCP_TITLE, 2) is None
    assert store.get_lesson_link(MCP_TITLE, 99) is None
    assert store.get_course_link("No Such Course") is None


def test_all_courses_metadata_parses_lessons(store):
    meta = {m["title"]: m for m in store.get_all_courses_metadata()}
    assert meta[MCP_TITLE]["lessons"][0] == {
        "lesson_number": 1, "lesson_title": "Lesson 1", "lesson_link": "https://ex/mcp/1",
    }
    assert "lessons_json" not in meta[MCP_TITLE]


def test_empty_store_reports_unknown_course(tmp_path):
    empty = VectorStore(str(tmp_path / "chroma"), "all-MiniLM-L6-v2")
    results = empty.search("anything", course_name="Whatever")
    assert results.error == "No course found matching 'Whatever'"


def test_clear_all_data(tmp_path):
    store = VectorStore(str(tmp_path / "chroma"), "all-MiniLM-L6-v2")
    store.add_course_metadata(course("Temp", "https://ex/temp", [(1, None)]))
    store.add_course_content(chunks("Temp", [(1, "Some text.")]))
    store.clear_all_data()
    assert store.get_course_count() == 0
    assert store.search("Some text").is_empty()


def test_course_without_link_or_instructor_can_be_added(tmp_path):
    # Regression: ChromaDB rejects None metadata values, so they must be dropped
    store = VectorStore(str(tmp_path / "chroma"), "all-MiniLM-L6-v2")
    store.add_course_metadata(Course(title="Bare Course", lessons=[Lesson(lesson_number=1, title="L")]))
    assert store.get_existing_course_titles() == ["Bare Course"]
    assert store.get_course_link("Bare Course") is None
    assert store.get_lesson_link("Bare Course", 1) is None


def test_chunks_without_lesson_number_can_be_added(tmp_path):
    # Documents without lesson markers produce chunks with lesson_number None
    store = VectorStore(str(tmp_path / "chroma"), "all-MiniLM-L6-v2")
    store.add_course_metadata(Course(title="No Lessons", course_link="https://ex/n"))
    store.add_course_content(chunks("No Lessons", [(None, "Plain text without lessons.")]))

    results = store.search("plain text", course_name="No Lessons")
    assert results.documents == ["Plain text without lessons."]
    assert results.metadata[0].get("lesson_number") is None
