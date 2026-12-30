import asyncio
from types import SimpleNamespace

import pytest

from qwen_uz_rag import (
    NOT_FOUND,
    Assistant,
    Index,
    format_answer,
    load_documents,
    main,
    normalize,
    split_text,
)


class FakeClient:
    """Qwen API o'rniga: so'rovni eslab qoladi, tayyor javob qaytaradi."""

    def __init__(self, reply="14 kunga beriladi [1]."):
        self.calls = []
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def index():
    return Index(load_documents("docs"))


@pytest.mark.parametrize(
    "question, heading",
    [
        ("Kutubxona shanba kuni nechada ochiladi?", "Ish vaqti"),
        ("Kitobni necha kunga olsam bo'ladi?", "Kitob olish"),
        ("A'zo bo'lishga qanday hujjatlar kerak?", "Ro'yxatdan o'tish"),
        ("Kitobni yo'qotib qo'ydim, nima qilaman?", "Yo'qolgan kitob"),
        ("Аъзо бўлиш учун қандай ҳужжат керак?", "Ro'yxatdan o'tish"),
    ],
)
def test_search_finds_right_section(index, question, heading):
    assert heading in index.search(question)[0][1].text


def test_normalize_unifies_apostrophes_and_cyrillic():
    assert normalize("Oʻqish") == normalize("O‘qish") == normalize("Ўқиш") == "o'qish"


def test_split_respects_limit_and_keeps_all_text():
    chunks = split_text("So'z. " * 500 + "x" * 2000, "a.txt", max_chars=300)
    assert all(0 < len(c.text) <= 300 for c in chunks)
    joined = "".join(c.text for c in chunks)
    assert joined.count("So'z.") == 500 and joined.count("x") == 2000


def test_ask_sends_context_and_returns_sources(index):
    client = FakeClient()
    answer = Assistant(index, client, "test-model").ask("Kitob necha kunga beriladi?")
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert "14 kunga" in call["messages"][1]["content"]
    assert "Manbalar:\n[1] namuna.md" in format_answer(answer)


def test_unrelated_question_does_not_call_model(index):
    client = FakeClient()
    assert Assistant(index, client).ask("Zzz qqq xyz?").text == NOT_FOUND
    assert client.calls == []


@pytest.mark.parametrize("reply", [NOT_FOUND, f'"{NOT_FOUND}"', "", None])
def test_no_sources_when_model_has_no_answer(index, reply):
    answer = Assistant(index, FakeClient(reply)).ask("Kitob narxi qancha?")
    assert answer.text == NOT_FOUND and answer.sources == []


def test_cli_reports_missing_key_and_folder(monkeypatch, capsys):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    assert main(["Savol"]) == 1
    assert "DASHSCOPE_API_KEY" in capsys.readouterr().err
    assert main(["Savol", "--docs", "yoq-papka"]) == 1


def test_telegram_splits_long_answer_and_hides_errors(index):
    bot = pytest.importorskip("telegram_bot")
    sent = []

    async def reply_text(text):
        sent.append(text)

    update = SimpleNamespace(
        message=SimpleNamespace(text="Kitob necha kunga?", reply_text=reply_text)
    )

    def run(assistant):
        sent.clear()
        context = SimpleNamespace(bot_data={"assistant": assistant})
        asyncio.run(bot.answer(update, context))

    run(Assistant(index, FakeClient("a" * 5000)))
    assert len(sent) == 2 and all(len(t) <= bot.LIMIT for t in sent)

    def broken(_):
        raise RuntimeError("maxfiy tafsilot")

    run(SimpleNamespace(ask=broken))
    assert len(sent) == 1 and "maxfiy" not in sent[0]
