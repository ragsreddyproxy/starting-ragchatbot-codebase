from unittest.mock import MagicMock

import pytest

from search_tools import CourseSearchTool, Tool, ToolManager
from vector_store import SearchResults


def results(*items):
    """Build SearchResults from (document, course_title, lesson_number) tuples."""
    return SearchResults(
        documents=[doc for doc, _, _ in items],
        metadata=[{"course_title": course, "lesson_number": lesson} for _, course, lesson in items],
        distances=[0.1] * len(items),
    )


@pytest.fixture
def store():
    store = MagicMock()
    store.get_lesson_link.side_effect = lambda course, n: f"https://x/{course}/lesson{n}"
    store.get_course_link.side_effect = lambda course: f"https://x/{course}"
    return store


@pytest.fixture
def tool(store):
    return CourseSearchTool(store)


# --- execute ------------------------------------------------------------------

def test_definition_shape(tool):
    definition = tool.get_tool_definition()
    assert definition["name"] == "search_course_content"
    assert definition["input_schema"]["required"] == ["query"]
    assert set(definition["input_schema"]["properties"]) == {"query", "course_name", "lesson_number"}


def test_passes_filters_to_store(tool, store):
    store.search.return_value = results(("text", "MCP", 1))
    tool.execute(query="clients", course_name="MCP", lesson_number=1)
    store.search.assert_called_once_with(query="clients", course_name="MCP", lesson_number=1)


def test_store_error_returned_verbatim(tool, store):
    store.search.return_value = SearchResults.empty("No course found matching 'Nope'")
    assert tool.execute(query="x", course_name="Nope") == "No course found matching 'Nope'"
    assert tool.last_sources == []


@pytest.mark.parametrize("course, lesson, expected", [
    (None, None, "No relevant content found."),
    ("MCP", None, "No relevant content found in course 'MCP'."),
    ("MCP", 3, "No relevant content found in course 'MCP' in lesson 3."),
    (None, 3, "No relevant content found in lesson 3."),
])
def test_empty_results_message(tool, store, course, lesson, expected):
    store.search.return_value = results()
    assert tool.execute(query="x", course_name=course, lesson_number=lesson) == expected


def test_formats_results_with_headers(tool, store):
    store.search.return_value = results(("first", "MCP", 1), ("second", "RAG", None))
    assert tool.execute(query="x") == "[MCP - Lesson 1]\nfirst\n\n[RAG]\nsecond"


# --- sources ------------------------------------------------------------------

def test_sources_deduplicated_and_use_lesson_link(tool, store):
    store.search.return_value = results(("a", "MCP", 1), ("b", "MCP", 1), ("c", "MCP", 2))
    tool.execute(query="x")
    assert tool.last_sources == [
        {"label": "MCP - Lesson 1", "url": "https://x/MCP/lesson1"},
        {"label": "MCP - Lesson 2", "url": "https://x/MCP/lesson2"},
    ]


def test_falls_back_to_course_link_without_lesson_link(tool, store):
    store.get_lesson_link.side_effect = None
    store.get_lesson_link.return_value = None
    store.search.return_value = results(("a", "MCP", 4))
    tool.execute(query="x")
    assert tool.last_sources == [{"label": "MCP - Lesson 4", "url": "https://x/MCP"}]


def test_no_lesson_number_uses_course_link(tool, store):
    store.search.return_value = results(("a", "MCP", None))
    tool.execute(query="x")
    assert tool.last_sources == [{"label": "MCP", "url": "https://x/MCP"}]
    store.get_lesson_link.assert_not_called()


def test_url_none_when_no_links(tool, store):
    store.get_lesson_link.side_effect = None
    store.get_lesson_link.return_value = None
    store.get_course_link.side_effect = None
    store.get_course_link.return_value = None
    store.search.return_value = results(("a", "MCP", 1))
    tool.execute(query="x")
    assert tool.last_sources == [{"label": "MCP - Lesson 1", "url": None}]


def test_lesson_zero_is_treated_as_a_lesson(tool, store):
    store.search.return_value = results(("a", "MCP", 0))
    assert tool.execute(query="x").startswith("[MCP - Lesson 0]")
    assert tool.last_sources == [{"label": "MCP - Lesson 0", "url": "https://x/MCP/lesson0"}]


# --- ToolManager --------------------------------------------------------------

class NamelessTool(Tool):
    def get_tool_definition(self):
        return {"description": "no name"}

    def execute(self, **kwargs):
        return ""


def test_register_and_list_definitions(tool):
    manager = ToolManager()
    manager.register_tool(tool)
    assert manager.get_tool_definitions() == [tool.get_tool_definition()]


def test_register_tool_without_name_raises():
    with pytest.raises(ValueError):
        ToolManager().register_tool(NamelessTool())


def test_execute_unknown_tool():
    assert ToolManager().execute_tool("missing", query="x") == "Tool 'missing' not found"


def test_execute_dispatches_kwargs(tool, store):
    store.search.return_value = results(("a", "MCP", 1))
    manager = ToolManager()
    manager.register_tool(tool)
    assert manager.execute_tool("search_course_content", query="x") == "[MCP - Lesson 1]\na"


def test_last_sources_and_reset(tool, store):
    manager = ToolManager()
    manager.register_tool(tool)
    assert manager.get_last_sources() == []

    store.search.return_value = results(("a", "MCP", 1))
    manager.execute_tool("search_course_content", query="x")
    assert manager.get_last_sources() == [{"label": "MCP - Lesson 1", "url": "https://x/MCP/lesson1"}]

    manager.reset_sources()
    assert manager.get_last_sources() == []
    assert tool.last_sources == []
