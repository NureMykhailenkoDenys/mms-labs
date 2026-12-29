import json
import os
import re
import sys
from pathlib import Path

from smart_home import Home, parse

KNOWLEDGE = json.loads((Path(__file__).parent / "knowledge.json").read_text(encoding="utf-8"))
HOMES = {}


def answer(text, user=0):
    home = HOMES.setdefault(user, Home())
    t = text.lower()
    words = set(re.findall(r"[\w'’-]+", t))
    if parse(text) and "?" not in text:
        return home.execute(text)
    best, score = None, 0
    for item in KNOWLEDGE:
        s = sum(any(w.startswith(k) for w in words) for k in item["keys"])
        if s > score:
            best, score = item, s
    if best:
        return best["answer"]
    return "Не знаю відповіді. Теми: " + ", ".join(i["topic"] for i in KNOWLEDGE) + "."


def run(token):
    from telegram import Update
    from telegram.ext import Application, CommandHandler, MessageHandler, filters
    recognizer = {}

    async def start(update: Update, context):
        await update.message.reply_text("Вітаю! Я бот-консультант з розумного будинку. Поставте запитання або "
                                        "надішліть команду текстом чи голосом, наприклад «увімкни світло на кухні».")

    async def on_text(update: Update, context):
        await update.message.reply_text(answer(update.message.text, update.effective_user.id))

    async def on_voice(update: Update, context):
        from speech_to_text import local_model
        if "f" not in recognizer:
            recognizer["f"] = local_model("small")
        file = await update.message.voice.get_file()
        path = Path(f"voice_{update.effective_user.id}.ogg")
        await file.download_to_drive(path)
        text = recognizer["f"](path)
        path.unlink()
        await update.message.reply_text(f"Розпізнано: {text}\n{answer(text, update.effective_user.id)}")

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.VOICE, on_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    print("Бот працює. Зупинка: Ctrl+C")
    app.run_polling()


if __name__ == "__main__":
    token = os.environ.get("BOT_TOKEN") or (Path("token.txt").read_text().strip() if Path("token.txt").exists() else "")
    if token and "--console" not in sys.argv:
        run(token)
    else:
        for line in sys.stdin:
            if line.strip():
                print(">", line.strip())
                print(answer(line))
