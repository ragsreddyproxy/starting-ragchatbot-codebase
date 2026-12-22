from session_manager import SessionManager


def test_session_ids_increment():
    manager = SessionManager()
    assert manager.create_session() == "session_1"
    assert manager.create_session() == "session_2"


def test_history_format():
    manager = SessionManager()
    sid = manager.create_session()
    manager.add_exchange(sid, "What is MCP?", "A protocol.")
    assert manager.get_conversation_history(sid) == "User: What is MCP?\nAssistant: A protocol."


def test_history_trimmed_to_max_exchanges():
    manager = SessionManager(max_history=2)
    sid = manager.create_session()
    for i in range(1, 5):
        manager.add_exchange(sid, f"q{i}", f"a{i}")

    assert len(manager.sessions[sid]) == 4
    assert manager.get_conversation_history(sid) == "User: q3\nAssistant: a3\nUser: q4\nAssistant: a4"


def test_unknown_none_or_empty_session_has_no_history():
    manager = SessionManager()
    assert manager.get_conversation_history(None) is None
    assert manager.get_conversation_history("session_99") is None
    sid = manager.create_session()
    assert manager.get_conversation_history(sid) is None


def test_add_message_creates_missing_session():
    # The frontend may send a session id the server forgot after a restart
    manager = SessionManager()
    manager.add_exchange("session_7", "q", "a")
    assert manager.get_conversation_history("session_7") == "User: q\nAssistant: a"


def test_clear_session():
    manager = SessionManager()
    sid = manager.create_session()
    manager.add_exchange(sid, "q", "a")
    manager.clear_session(sid)
    assert manager.get_conversation_history(sid) is None
    manager.clear_session("unknown")  # no error


def test_sessions_are_isolated():
    manager = SessionManager()
    a, b = manager.create_session(), manager.create_session()
    manager.add_exchange(a, "qa", "aa")
    assert manager.get_conversation_history(b) is None
