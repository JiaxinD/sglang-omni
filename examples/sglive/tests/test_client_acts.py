"""What the acts of a task become in the calls to a client, with --client-screen."""

from __future__ import annotations

import asyncio

import pytest
from gateway.executor import executor
from test_client_screen import Voxt, work


@pytest.mark.parametrize(
    "command,sent",
    [
        # A listed control of that name is pressed as such.
        ("click 140 430 Send button", {"control": 3, "element": "Send button"}),
        ("click 140 430 send", {"control": 3, "element": "send"}),
        ("double 140 430 Send", {"control": 3, "element": "Send"}),
        # Everything else goes to the position, and the client judges what is there.
        ("click 900 900 the map", {"x": 900, "y": 900, "element": "the map"}),
        # Only a group or a field is listed there, and what it holds may not be.
        ("click 550 500 Cancel", {"x": 550, "y": 500, "element": "Cancel"}),
        ("click 300 230 word", {"x": 300, "y": 230, "element": "word"}),
        # Without a name nothing says that the model means another control.
        ("click 340 430", {"x": 340, "y": 430, "element": ""}),
        ("double #2", {"control": 2, "element": "Remember"}),
        ("double 900 900 photo", {"x": 900, "y": 900, "element": "photo"}),
        (
            "drag 0 10 1000 20 photo",
            {"strokes": [[[0, 10], [1000, 20]]], "element": "photo"},
        ),
        ("drag #2 500 600", {"strokes": [[[110, 320], [500, 600]]]}),
        ("scroll -300", {"dy": -300, "element": ""}),
        ("scroll 900 400 300", {"x": 900, "y": 400, "dy": 300, "element": ""}),
    ],
)
def test_the_pointer_goes_to_a_listed_control_or_a_position(
    monkeypatch: pytest.MonkeyPatch, command: str, sent: dict
) -> None:
    voxt = Voxt({"result": "done", "change": "seen"})
    _, events, _ = asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    kinds = {"double": "double_click"}
    kind = command.split()[0]
    expected = {"action": kinds.get(kind, kind), "view": "v1", "element": "Remember"}
    assert voxt.acts == [expected | sent]
    assert "succeeded" in [event.get("status") for event in events]


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("command", ["click 900 900 Send", "double 900 900 Send"])
def test_a_click_beside_its_listed_target_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, command: str, cut: bool
) -> None:
    """The list of a crowded screen is cut, and the control at the position may be missing from it."""
    voxt = Voxt({"result": "done"})
    voxt.cut = cut
    _, events, asked = asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    assert [(act["x"], act["y"]) for act in voxt.acts] == ([(900, 900)] if cut else [])
    told = r"FAILED: \"Send\" is #3, not at that position"
    assert (told in asked[1]) != cut


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize(
    "command,there",
    [
        ("click 340 430 Save", r"#5 \"Don't Save\""),
        ("double 340 430 Save", r"#5 \"Don't Save\""),
        ("click 440 430 No", r"#6 \"Yes\""),
        ("click 110 320 Forget", r"#2 \"Remember\""),
        # A larger control of that name is around the button.
        ("click 140 430 Send later", r"#3 \"Send\""),
    ],
)
def test_a_click_on_a_button_of_another_name_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, command: str, there: str, cut: bool
) -> None:
    voxt = Voxt()
    voxt.cut = cut
    _, _, asked = asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    assert voxt.acts == []
    assert f"FAILED: {there} is at that position, not" in asked[1]


@pytest.mark.parametrize("pixels", ["99999999999999999999", "100001", "-100001", "0"])
def test_a_scroll_that_the_client_cannot_do_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, pixels: str
) -> None:
    """A number too large for Go would end the connection of every task."""
    voxt = Voxt()
    _, _, asked = asyncio.run(work(monkeypatch, voxt, f"scroll {pixels}", "done ok"))
    assert voxt.acts == [] and "FAILED: DY is 1 to 100000 pixels" in asked[1]


@pytest.mark.parametrize(
    "command", ["click 1200 10 the map", "drag 10 10 10 1001 it", "drag #2 -5 10"]
)
def test_a_position_outside_the_screen_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    voxt = Voxt()
    _, _, asked = asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    assert voxt.acts == [] and "FAILED: the position is outside" in asked[1]
    # Some models count in pixels.
    assert "0 to 1000" not in asked[1].split("FAILED: ")[1]


def test_the_model_looks_after_a_scroll_came_to_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settled: list[int] = []
    voxt = Voxt({"result": "done"})

    async def settle(*arguments: object) -> None:
        settled.append(voxt.looks)

    monkeypatch.setattr(executor.Executor, "settle", settle)
    asyncio.run(work(monkeypatch, voxt, "scroll 300", "done ok"))
    assert settled == [1]


@pytest.mark.parametrize(
    "command,why",
    [
        ("click Shift 140 430 Send", "with a key held"),
        ("hold d 3001", "1 to 3000 milliseconds"),
        ("hold d 0", "1 to 3000 milliseconds"),
    ],
)
def test_the_client_is_not_asked_for_what_it_cannot_do_yet(
    monkeypatch: pytest.MonkeyPatch, command: str, why: str
) -> None:
    voxt = Voxt()
    _, _, asked = asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    assert voxt.acts == [] and "FAILED: " in asked[1] and why in asked[1]


@pytest.mark.parametrize(
    "command,act",
    [
        ("type hello there", {"action": "type", "text": "hello there"}),
        ('type_json "a\\nb "', {"action": "type", "text": "a\nb "}),
        ('append_json " more"', {"action": "type", "text": " more"}),
        ("enter", {"action": "key", "key": "Enter"}),
        ("key Command+l", {"action": "key", "key": "Command+l"}),
        ("hold ArrowRight+d 800", {"action": "key", "key": "ArrowRight+d", "ms": 800}),
    ],
)
def test_text_and_keys_go_to_the_window_of_the_look(
    monkeypatch: pytest.MonkeyPatch, command: str, act: dict
) -> None:
    voxt = Voxt({"result": "done", "change": "seen", "checked": "value"})
    asyncio.run(work(monkeypatch, voxt, command, "done ok"))
    assert voxt.acts == [{**act, "view": "v1"}]


@pytest.mark.parametrize(
    "command,act",
    [
        ("ask enter", {"action": "key", "key": "Enter"}),
        ("ask key Command+d", {"action": "key", "key": "Command+d"}),
        ("ask hold d 800", {"action": "key", "key": "d", "ms": 800}),
        (
            "ask click #6 Yes",
            {"action": "click", "control": 6, "element": "Yes"},
        ),
    ],
)
def test_the_models_mark_reaches_the_client(
    monkeypatch: pytest.MonkeyPatch, command: str, act: dict
) -> None:
    """A chat box sends on Return, and only the model knows: the client got the key without the mark and did not ask."""
    done = {"result": "done", "change": "seen"}
    voxt = Voxt(done, done)
    asyncio.run(work(monkeypatch, voxt, f"type hello\n{command}", "done ok"))
    assert voxt.acts == [
        {"action": "type", "text": "hello", "view": "v1"},
        {**act, "view": "v1", "ask": True},
    ]


def test_an_app_opens_from_any_window(monkeypatch: pytest.MonkeyPatch) -> None:
    voxt = Voxt({"result": "done"})
    # What comes after it was planned on another window.
    reply = "open TextEdit\ntype hello"
    _, events, _ = asyncio.run(work(monkeypatch, voxt, reply, "done ok"))
    assert voxt.acts == [{"action": "open_app", "name": "TextEdit"}]
    statuses = [event["status"] for event in events if event["type"] == "action"]
    assert statuses == ["succeeded"]


@pytest.mark.parametrize(
    "result,message",
    [
        ({"result": "done", "change": "none"}, "no change seen"),
        ({"result": "done"}, "nobody checked whether the screen changed"),
        ({"result": "done", "change": "seen"}, ""),
        ({"result": "unsure", "message": "It may be there."}, "It may be there."),
    ],
)
def test_the_event_says_what_the_client_said(
    monkeypatch: pytest.MonkeyPatch, result: dict, message: str
) -> None:
    run = work(monkeypatch, Voxt(result), "click #2", "done ok")
    _, events, _ = asyncio.run(run)
    assert [event["message"] for event in events if event["type"] == "action"] == [
        message
    ]


@pytest.mark.parametrize("first", ["click #1", "click 900 900 it", "key Command+l"])
def test_one_reply_focuses_a_field_and_types_into_it(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """The client did not check whether the first act changed anything, which does not end the reply."""
    voxt = Voxt({"result": "done"}, {"result": "done", "change": "seen"})
    asyncio.run(work(monkeypatch, voxt, f"{first}\ntype hello", "done ok"))
    assert [act["view"] for act in voxt.acts] == ["v1", "v1"]
    assert voxt.acts[1] == {"action": "type", "text": "hello", "view": "v1"}


def test_text_that_may_be_there_is_looked_at_before_the_next_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt({"result": "unsure", "message": "The field does not say."})
    _, _, asked = asyncio.run(work(monkeypatch, voxt, "type hello\nenter", "done ok"))
    assert len(voxt.acts) == 1 and voxt.looks == 2
    assert "UNSURE: The field does not say; check" in asked[1]


def test_a_key_that_the_user_allowed_cannot_be_undone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voxt = Voxt({"result": "done", "confirmed": True})
    _, _, asked = asyncio.run(work(monkeypatch, voxt, "enter", "done ok"))
    assert "cannot be undone" in asked[1]
