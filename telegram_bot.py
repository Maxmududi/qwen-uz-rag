"""Telegram orqali savol-javob. Ishga tushirish: python telegram_bot.py"""

from __future__ import annotations

import asyncio
import logging
import os

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from qwen_uz_rag import Assistant, Index, format_answer, load_documents

LIMIT = 4096  # Telegram xabarining eng katta uzunligi
log = logging.getLogger(__name__)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Assalomu alaykum! Hujjatlar bo'yicha savolingizni yozing."
    )


async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    assistant: Assistant = context.bot_data["assistant"]
    try:
        result = await asyncio.to_thread(assistant.ask, update.message.text)
        text = format_answer(result)
    except Exception:
        log.exception("Qwen so'rovida xato")
        text = "Hozir javob bera olmadim. Birozdan keyin qayta urinib ko'ring."
    for i in range(0, len(text), LIMIT):
        await update.message.reply_text(text[i : i + LIMIT])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    # httpx jurnali so'rov manzilini, u bilan birga bot tokenini ham yozadi.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN o'rnatilmagan. README'ga qarang.")
    app = Application.builder().token(token).build()
    docs = os.getenv("DOCS_DIR") or "docs"
    app.bot_data["assistant"] = Assistant(Index(load_documents(docs)))
    app.add_handler(CommandHandler("start", start))
    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND & filters.UpdateType.MESSAGE, answer
        )
    )
    app.run_polling()


if __name__ == "__main__":
    main()
