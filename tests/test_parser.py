from __future__ import annotations

import json

import pytest

from schoolio.schedule_detection import GradedItem
from schoolio.sync.parser import _fallback_parse, classify_item_type


class TestClassifyItemType:
    def test_fixed_types(self) -> None:
        for t in ("quiz", "exam", "test", "midterm", "final", "lab practical", "Quiz", "EXAM"):
            assert classify_item_type(t) == "fixed", f"failed for {t}"

    def test_due_date_types(self) -> None:
        for t in ("assignment", "homework", "project", "essay", "paper", "discussion", "lab report"):
            assert classify_item_type(t) == "due_date", f"failed for {t}"

    def test_unknown_defaults_to_due_date(self) -> None:
        assert classify_item_type("extra credit") == "due_date"
        assert classify_item_type("participation") == "due_date"
        assert classify_item_type("") == "due_date"


class TestFallbackParse:
    def test_empty_content(self) -> None:
        assert _fallback_parse(None) == []
        assert _fallback_parse("") == []

    def test_parses_list(self) -> None:
        data = [{"name": "HW1", "due_date": "10/15", "type": "assignment"}]
        result = _fallback_parse(json.dumps(data))
        assert len(result) == 1
        assert result[0].name == "HW1"

    def test_parses_dict_with_items(self) -> None:
        data = {"items": [{"name": "Quiz 1", "due_date": "9/1", "type": "quiz"}]}
        result = _fallback_parse(json.dumps(data))
        assert len(result) == 1
        assert result[0].name == "Quiz 1"

    def test_invalid_json_returns_empty(self) -> None:
        assert _fallback_parse("not json at all") == []

    def test_empty_list_from_json(self) -> None:
        assert _fallback_parse("[]") == []

    def test_empty_dict_items(self) -> None:
        assert _fallback_parse('{"items": []}') == []


class TestParseOnePdf:
    def test_no_schedule_pages_extracts_full_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_doc = type(
            "FakeDoc",
            (),
            {
                "__enter__": lambda s: s,
                "__exit__": lambda *a: None,  # noqa: ARG005
                "close": lambda: None,
                "__iter__": lambda s: iter([type("FakePage", (), {"get_text": lambda self: "Full text content"})()]),  # noqa: ARG005
                "__getitem__": lambda s, i: type("FakePage", (), {"get_text": lambda self: "Full text content"})(),  # noqa: ARG005
                "__len__": lambda s: 1,  # noqa: ARG005
            },
        )

        monkeypatch.setattr("schoolio.sync.parser.fitz.open", lambda path: fake_doc)  # noqa: ARG005
        monkeypatch.setattr("schoolio.sync.parser.find_schedule_pages", lambda doc: [])  # noqa: ARG005

        fake_response = type(
            "Resp",
            (),
            {
                "choices": [
                    type(
                        "Choice",
                        (),
                        {
                            "message": type(
                                "Msg",
                                (),
                                {
                                    "tool_calls": [
                                        type(
                                            "TC",
                                            (),
                                            {
                                                "function": type(
                                                    "Func",
                                                    (),
                                                    {
                                                        "arguments": json.dumps(
                                                            {
                                                                "items": [
                                                                    {
                                                                        "name": "HW1",
                                                                        "due_date": "10/15",
                                                                        "type": "assignment",
                                                                    }
                                                                ]
                                                            }
                                                        )
                                                    },
                                                )
                                            },
                                        )
                                    ]
                                },
                            )
                        },
                    )
                ]
            },
        )
        fake_client = type(
            "Client",
            (),
            {
                "chat": type(
                    "Chat",
                    (),
                    {
                        "completions": type(
                            "Completions",
                            (),
                            {
                                "create": lambda **kw: fake_response  # noqa: ARG005
                            },
                        )
                    },
                )
            },
        )

        from schoolio.sync.parser import _parse_one_pdf

        result = _parse_one_pdf("fake.pdf", fake_client, "test-model")
        assert len(result) == 1
        assert result[0].name == "HW1"

    def test_no_tool_calls_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_doc = type(
            "FakeDoc",
            (),
            {
                "__enter__": lambda s: s,
                "__exit__": lambda *a: None,  # noqa: ARG005
                "close": lambda: None,
                "__iter__": lambda s: iter([]),  # noqa: ARG005
                "__getitem__": lambda s, i: type("FakePage", (), {"get_text": lambda self: "content"})(),  # noqa: ARG005
                "__len__": lambda s: 0,  # noqa: ARG005
            },
        )
        monkeypatch.setattr("schoolio.sync.parser.fitz.open", lambda path: fake_doc)  # noqa: ARG005
        monkeypatch.setattr("schoolio.sync.parser.find_schedule_pages", lambda doc: [])  # noqa: ARG005

        fake_response = type(
            "Resp",
            (),
            {
                "choices": [
                    type(
                        "Choice",
                        (),
                        {
                            "message": type(
                                "Msg",
                                (),
                                {
                                    "tool_calls": None,
                                    "content": json.dumps(
                                        [{"name": "Fallback Item", "due_date": "11/1", "type": "project"}]
                                    ),
                                },
                            )
                        },
                    )
                ]
            },
        )
        fake_client = type(
            "Client",
            (),
            {
                "chat": type(
                    "Chat",
                    (),
                    {
                        "completions": type(
                            "Completions",
                            (),
                            {
                                "create": lambda **kw: fake_response  # noqa: ARG005
                            },
                        )
                    },
                )
            },
        )

        from schoolio.sync.parser import _parse_one_pdf

        result = _parse_one_pdf("fake.pdf", fake_client, "test-model")
        assert len(result) == 1
        assert result[0].name == "Fallback Item"

    def test_no_text_extracted_returns_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_doc = type(
            "FakeDoc",
            (),
            {
                "__enter__": lambda s: s,
                "__exit__": lambda *a: None,  # noqa: ARG005
                "close": lambda: None,
                "__iter__": lambda s: iter([type("FakePage", (), {"get_text": lambda self: ""})()]),  # noqa: ARG005
                "__getitem__": lambda s, i: type("FakePage", (), {"get_text": lambda self: ""})(),  # noqa: ARG005
                "__len__": lambda s: 1,  # noqa: ARG005
            },
        )
        monkeypatch.setattr("schoolio.sync.parser.fitz.open", lambda path: fake_doc)  # noqa: ARG005
        monkeypatch.setattr("schoolio.sync.parser.find_schedule_pages", lambda doc: [])  # noqa: ARG005

        fake_client = type(
            "Client",
            (),
            {
                "chat": type(
                    "Chat",
                    (),
                    {
                        "completions": type(
                            "Completions",
                            (),
                            {
                                "create": lambda **kw: None  # noqa: ARG005
                            },
                        )
                    },
                )
            },
        )

        from schoolio.sync.parser import _parse_one_pdf

        result = _parse_one_pdf("fake.pdf", fake_client, "test-model")
        assert result == []


class TestParseSyllabi:
    def test_parses_multiple_pdfs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        items1 = [GradedItem(name="A1", due_date="9/1", type="assignment")]
        items2 = [GradedItem(name="Q1", due_date="9/5", type="quiz")]

        call_count = 0

        def fake_parse_one(path, client, model):
            nonlocal call_count
            call_count += 1
            return items1 if call_count == 1 else items2

        monkeypatch.setattr("schoolio.sync.parser._parse_one_pdf", fake_parse_one)

        cfg = type("cfg", (), {"llm_base_url": "http://fake", "llm_api_key": "key", "llm_model": "m"})
        from schoolio.sync.parser import parse_syllabi

        result = parse_syllabi(["a.pdf", "b.pdf"], cfg)
        assert len(result) == 2

    def test_parse_error_does_not_crash(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_parse_one(path, client, model):
            raise RuntimeError("LLM failure")

        monkeypatch.setattr("schoolio.sync.parser._parse_one_pdf", fake_parse_one)

        cfg = type("cfg", (), {"llm_base_url": "http://fake", "llm_api_key": "key", "llm_model": "m"})
        from schoolio.sync.parser import parse_syllabi

        result = parse_syllabi(["a.pdf"], cfg)
        assert result == []
