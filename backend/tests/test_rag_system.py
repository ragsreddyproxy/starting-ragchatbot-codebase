from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rag_system import RAGSystem

CONFIG = SimpleNamespace(
    CHUNK_SIZE=800, CHUNK_OVERLAP=100, CHROMA_PATH="unused", EMBEDDING_MODEL="unused",
    MAX_RESULTS=5, ANTHROPIC_API_KEY="k", ANTHROPIC_MODEL="m", MAX_HISTORY=2,
)


@pytest.fixture
def rag():
    with patch("rag_system.VectorStore"), patch("rag_system.AIGenerator"):
        system = RAGSystem(CONFIG)
    system.ai_generator.generate_response.return_value = "the answer"
    system.vector_store.get_existing_course_titles.return_value = []
    return system


# --- query --------------------------------------------------------------------

def test_query_passes_prompt_tools_and_manager(rag):
    rag.query("What is MCP?")
    kwargs = rag.ai_generator.generate_response.call_args.kwargs
    assert kwargs["query"] == "Answer this question about course materials: What is MCP?"
    assert kwargs["conversation_history"] is None
    assert kwargs["tools"] == rag.tool_manager.get_tool_definitions()
    assert kwargs["tools"][0]["name"] == "search_course_content"
    assert kwargs["tool_manager"] is rag.tool_manager


def test_query_returns_and_resets_sources(rag):
    sources = [{"label": "MCP - Lesson 1", "url": "https://x"}]

    def fake_generate(**kwargs):
        rag.search_tool.last_sources = sources
        return "the answer"

    rag.ai_generator.generate_response.side_effect = fake_generate

    assert rag.query("q") == ("the answer", sources)
    assert rag.search_tool.last_sources == []


def test_query_without_search_has_no_sources(rag):
    assert rag.query("Hi") == ("the answer", [])


def test_query_records_exchange_and_uses_history(rag):
    sid = rag.session_manager.create_session()
    rag.query("first question", sid)
    assert rag.ai_generator.generate_response.call_args.kwargs["conversation_history"] is None

    rag.query("second question", sid)
    history = rag.ai_generator.generate_response.call_args.kwargs["conversation_history"]
    # The raw question is stored, not the wrapped prompt
    assert history == "User: first question\nAssistant: the answer"


def test_query_without_session_stores_nothing(rag):
    rag.query("q")
    assert rag.session_manager.sessions == {}


# --- add_course_folder -----------------------------------------------------------

COURSE_TEMPLATE = "Course Title: {title}\nCourse Link: https://c\nCourse Instructor: I\n\nLesson 1: L\nSome content here.\n"


def write_course(folder, filename, title):
    (folder / filename).write_text(COURSE_TEMPLATE.format(title=title))


def test_missing_folder(rag, tmp_path):
    assert rag.add_course_folder(str(tmp_path / "nope")) == (0, 0)


def test_adds_new_courses_and_skips_existing(rag, tmp_path):
    write_course(tmp_path, "a.txt", "Course A")
    write_course(tmp_path, "b.txt", "Course B")
    rag.vector_store.get_existing_course_titles.return_value = ["Course A"]

    assert rag.add_course_folder(str(tmp_path)) == (1, 1)
    added = rag.vector_store.add_course_metadata.call_args.args[0]
    assert added.title == "Course B"
    rag.vector_store.add_course_content.assert_called_once()


def test_ignores_unsupported_files(rag, tmp_path):
    write_course(tmp_path, "notes.md", "Markdown Course")
    (tmp_path / "subdir.txt").mkdir()
    assert rag.add_course_folder(str(tmp_path)) == (0, 0)
    rag.vector_store.add_course_metadata.assert_not_called()


def test_duplicate_titles_in_one_folder_added_once(rag, tmp_path):
    write_course(tmp_path, "a.txt", "Same")
    write_course(tmp_path, "b.txt", "Same")
    assert rag.add_course_folder(str(tmp_path)) == (1, 1)


def test_clear_existing(rag, tmp_path):
    rag.add_course_folder(str(tmp_path), clear_existing=True)
    rag.vector_store.clear_all_data.assert_called_once()


def test_course_analytics(rag):
    rag.vector_store.get_course_count.return_value = 2
    rag.vector_store.get_existing_course_titles.return_value = ["A", "B"]
    assert rag.get_course_analytics() == {"total_courses": 2, "course_titles": ["A", "B"]}
