"""API tests. RAGSystem is replaced with a mock before app.py is imported,
so no ChromaDB or embedding model is loaded and Claude is never called."""
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from session_manager import SessionManager

BACKEND_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app_module():
    # app.py mounts "../frontend" relative to the working directory
    previous = os.getcwd()
    os.chdir(BACKEND_DIR)
    try:
        with patch("rag_system.RAGSystem") as rag_cls:
            rag_cls.return_value = MagicMock()
            import app
        yield app
    finally:
        os.chdir(previous)


@pytest.fixture
def rag(app_module):
    mock = MagicMock()
    mock.session_manager = SessionManager()
    app_module.rag_system = mock
    return mock


@pytest.fixture
def client(app_module):
    # Not used as a context manager, so the startup ingestion does not run
    return TestClient(app_module.app)


def test_query_creates_session(client, rag):
    rag.query.return_value = ("An answer", [])
    response = client.post("/api/query", json={"query": "What is MCP?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "An answer", "sources": [], "session_id": "session_1"}
    rag.query.assert_called_once_with("What is MCP?", "session_1")


def test_query_reuses_given_session(client, rag):
    rag.query.return_value = ("ok", [])
    response = client.post("/api/query", json={"query": "q", "session_id": "session_9"})

    assert response.json()["session_id"] == "session_9"
    rag.query.assert_called_once_with("q", "session_9")
    assert rag.session_manager.session_counter == 0


def test_query_sources_serialized(client, rag):
    rag.query.return_value = ("ok", [
        {"label": "MCP - Lesson 1", "url": "https://x/1"},
        {"label": "MCP", "url": None},
    ])
    sources = client.post("/api/query", json={"query": "q"}).json()["sources"]
    assert sources == [
        {"label": "MCP - Lesson 1", "url": "https://x/1"},
        {"label": "MCP", "url": None},
    ]


def test_query_error_returns_500(client, rag):
    rag.query.side_effect = RuntimeError("model exploded")
    response = client.post("/api/query", json={"query": "q"})
    assert response.status_code == 500
    assert response.json() == {"detail": "model exploded"}


def test_query_requires_query_field(client, rag):
    assert client.post("/api/query", json={}).status_code == 422


def test_courses(client, rag):
    rag.get_course_analytics.return_value = {"total_courses": 2, "course_titles": ["A", "B"]}
    response = client.get("/api/courses")
    assert response.status_code == 200
    assert response.json() == {"total_courses": 2, "course_titles": ["A", "B"]}


def test_courses_error_returns_500(client, rag):
    rag.get_course_analytics.side_effect = RuntimeError("db gone")
    response = client.get("/api/courses")
    assert response.status_code == 500
    assert response.json() == {"detail": "db gone"}


def test_root_serves_frontend(client, rag):
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="newChatButton"' in response.text


def test_startup_loads_docs_folder(app_module, rag):
    # Entering the client as a context manager runs the lifespan startup
    rag.add_course_folder.return_value = (4, 501)
    with TestClient(app_module.app):
        pass
    rag.add_course_folder.assert_called_once_with("../docs", clear_existing=False)


def test_startup_survives_ingestion_error(app_module, rag):
    rag.add_course_folder.side_effect = RuntimeError("bad document")
    with TestClient(app_module.app) as client:
        rag.get_course_analytics.return_value = {"total_courses": 0, "course_titles": []}
        assert client.get("/api/courses").status_code == 200
