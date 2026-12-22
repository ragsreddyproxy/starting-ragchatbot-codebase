from unittest.mock import MagicMock

import pytest

from ai_generator import AIGenerator
from conftest import make_response, text_block, thinking_block, tool_use_block

TOOLS = [{"name": "search_course_content", "input_schema": {"type": "object"}}]


@pytest.fixture
def generator():
    gen = AIGenerator(api_key="test-key", model="test-model")
    gen.client = MagicMock()
    return gen


def sent_params(generator, call_index=0):
    return generator.client.messages.create.call_args_list[call_index].kwargs


def test_request_has_no_temperature(generator):
    generator.client.messages.create.return_value = make_response(text_block("hi"))
    generator.generate_response("question")

    params = sent_params(generator)
    assert "temperature" not in params
    assert params["model"] == "test-model"
    assert params["max_tokens"] == 800


def test_extract_text_skips_thinking_blocks():
    response = make_response(thinking_block("pondering"), text_block("Hello "), text_block("world"))
    assert AIGenerator._extract_text(response) == "Hello world"


def test_extract_text_with_only_thinking_is_empty():
    assert AIGenerator._extract_text(make_response(thinking_block())) == ""


def test_history_appended_to_system_prompt(generator):
    generator.client.messages.create.return_value = make_response(text_block("ok"))
    generator.generate_response("q", conversation_history="User: hi\nAssistant: hello")

    system = sent_params(generator)["system"]
    assert system.startswith(AIGenerator.SYSTEM_PROMPT)
    assert system.endswith("Previous conversation:\nUser: hi\nAssistant: hello")


def test_no_history_uses_plain_system_prompt(generator):
    generator.client.messages.create.return_value = make_response(text_block("ok"))
    generator.generate_response("q")
    assert sent_params(generator)["system"] == AIGenerator.SYSTEM_PROMPT


def test_without_tools_no_tool_params(generator):
    generator.client.messages.create.return_value = make_response(text_block("ok"))
    generator.generate_response("q")

    params = sent_params(generator)
    assert "tools" not in params
    assert "tool_choice" not in params


def test_direct_answer_makes_one_call(generator):
    generator.client.messages.create.return_value = make_response(thinking_block(), text_block("Paris"))
    tool_manager = MagicMock()

    answer = generator.generate_response("Capital of France?", tools=TOOLS, tool_manager=tool_manager)

    assert answer == "Paris"
    assert generator.client.messages.create.call_count == 1
    assert sent_params(generator)["tool_choice"] == {"type": "auto"}
    tool_manager.execute_tool.assert_not_called()


@pytest.fixture
def tool_round(generator):
    """Run one query where Claude asks for a search, then answers."""
    first = make_response(
        thinking_block(),
        tool_use_block("search_course_content", {"query": "mcp", "lesson_number": 5}, id="toolu_42"),
        stop_reason="tool_use",
    )
    second = make_response(thinking_block(), text_block("Lesson 5 covers clients."))
    generator.client.messages.create.side_effect = [first, second]

    tool_manager = MagicMock()
    tool_manager.execute_tool.return_value = "[MCP - Lesson 5]\nsome content"

    answer = generator.generate_response("What is in lesson 5?", tools=TOOLS, tool_manager=tool_manager)
    return answer, first, tool_manager


def test_tool_is_executed_with_claude_input(tool_round):
    _, _, tool_manager = tool_round
    tool_manager.execute_tool.assert_called_once_with("search_course_content", query="mcp", lesson_number=5)


def test_second_call_carries_tool_result(generator, tool_round):
    _, first, _ = tool_round
    messages = sent_params(generator, 1)["messages"]

    assert messages[0] == {"role": "user", "content": "What is in lesson 5?"}
    assert messages[1] == {"role": "assistant", "content": first.content}
    assert messages[2] == {
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": "toolu_42",
            "content": "[MCP - Lesson 5]\nsome content",
        }],
    }


def test_second_call_keeps_tools_and_forbids_more_tool_use(generator, tool_round):
    # Thinking blocks are bound to the tools list: changing or dropping it
    # makes the API return a 400. tool_choice "none" stops a second search.
    first_params = sent_params(generator, 0)
    second_params = sent_params(generator, 1)

    assert second_params["tools"] == first_params["tools"] == TOOLS
    assert second_params["tool_choice"] == {"type": "none"}
    assert second_params["system"] == first_params["system"]
    assert "temperature" not in second_params


def test_answer_comes_from_second_response(generator, tool_round):
    answer, _, _ = tool_round
    assert answer == "Lesson 5 covers clients."
    assert generator.client.messages.create.call_count == 2


def test_first_call_messages_not_mutated(generator, tool_round):
    # The tool round copies the message list rather than appending to it
    assert len(sent_params(generator, 0)["messages"]) == 1
