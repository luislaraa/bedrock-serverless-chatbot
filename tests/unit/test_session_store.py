import time

from chatbot.session_store import SessionStore, dumps_history, loads_history, trim_history
from tests.conftest import SESSIONS_TABLE


def user(text):
    return {"role": "user", "content": [{"text": text}]}


def assistant(text):
    return {"role": "assistant", "content": [{"text": text}]}


def tool_exchange(tid):
    return [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": tid, "name": "x", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": tid, "content": [{"json": {}}]}}]},
    ]


def test_bytes_round_trip():
    history = [
        user("hi"),
        {
            "role": "assistant",
            "content": [{"reasoningContent": {"redactedContent": b"\x00\x01opaque"}}, {"text": "hello"}],
        },
    ]
    assert loads_history(dumps_history(history)) == history


def test_trim_cuts_only_at_user_text_boundaries():
    history = [user("a"), *tool_exchange("1"), assistant("A"), user("b"), *tool_exchange("2"), assistant("B")]
    trimmed = trim_history(history, max_messages=5)
    assert trimmed[0] == user("b")
    assert len(trimmed) == 4
    # Never starts with an orphaned toolResult.
    assert "toolResult" not in trimmed[0]["content"][0]


def test_trim_by_size():
    big = "x" * 1000
    history = [user(big), assistant(big), user("recent"), assistant("ok")]
    assert trim_history(history, max_messages=100, max_bytes=500) == [user("recent"), assistant("ok")]


def test_save_and_load(ddb):
    store = SessionStore(ddb, SESSIONS_TABLE, ttl_hours=1)
    history = [user("hi"), assistant("hello")]
    store.save("s1", "anon#s1", history)

    loaded, owner = store.load("s1")
    assert loaded == history
    assert owner == "anon#s1"
    item = ddb.get_item(TableName=SESSIONS_TABLE, Key={"session_id": {"S": "s1"}})["Item"]
    assert int(item["expires_at"]["N"]) > time.time() + 3000


def test_missing_session(ddb):
    assert SessionStore(ddb, SESSIONS_TABLE).load("nope") == ([], None)


def test_expired_session_is_ignored(ddb):
    store = SessionStore(ddb, SESSIONS_TABLE, ttl_hours=0)
    store.save("s1", "anon#s1", [user("hi"), assistant("hello")])
    assert store.load("s1") == ([], None)


def test_session_cannot_be_overwritten_by_another_owner(ddb):
    import pytest
    from botocore.exceptions import ClientError

    store = SessionStore(ddb, SESSIONS_TABLE)
    store.save("s1", "user#alice", [user("hi"), assistant("hello")])
    with pytest.raises(ClientError):
        store.save("s1", "user#mallory", [user("pwned"), assistant("ok")])
