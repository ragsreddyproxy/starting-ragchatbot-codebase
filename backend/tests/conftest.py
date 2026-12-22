"""Shared fixtures for the backend tests.

`pythonpath = ["backend"]` in pyproject.toml makes the flat imports
(`from vector_store import ...`) work from the repo root.
"""
from types import SimpleNamespace

import pytest


# --- Fake Anthropic responses ------------------------------------------------

def text_block(text):
    return SimpleNamespace(type="text", text=text)


def thinking_block(thinking=""):
    return SimpleNamespace(type="thinking", thinking=thinking, signature="sig")


def tool_use_block(name, input, id="toolu_1"):
    return SimpleNamespace(type="tool_use", name=name, input=input, id=id)


def make_response(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


# --- Course documents ---------------------------------------------------------

SAMPLE_COURSE = """Course Title: Building Testable Apps
Course Link: https://example.com/course
Course Instructor: Ada Lovelace

Lesson 0: Introduction
Lesson Link: https://example.com/lesson0
Welcome to the course. We will learn about testing. Testing makes code reliable.

Lesson 1: Mocks
Lesson Link: https://example.com/lesson1
Mocks replace real collaborators. They make tests fast. They also make tests deterministic.

Lesson 2: Fixtures
Fixtures set up shared state. Pytest injects them by name. They keep tests short.
"""


@pytest.fixture
def sample_course_file(tmp_path):
    path = tmp_path / "course.txt"
    path.write_text(SAMPLE_COURSE, encoding="utf-8")
    return path
