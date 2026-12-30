# qwen-uz-rag

O'zbekcha hujjatlar bo'yicha savol-javob boti. Alibaba'ning **Qwen** modellari bilan ishlaydi.

*A small question-answering bot for Uzbek documents, powered by Qwen. [English below](#english).*

## Nima qiladi

1. Papkadagi `.txt` va `.md` hujjatlarni o'qiydi.
2. Savolga mos parchalarni topadi.
3. Qwen'dan faqat shu parchalar asosida javob so'raydi va manbalarni ko'rsatadi.

Mos parcha topilmasa, modelga so'rov yubormaydi.

**O'zbek tili uchun:**

- `oʻ`, `o‘`, `o'` kabi har xil tutuq belgilarini bir xil deb biladi.
- Kirillcha savol bo'yicha lotincha hujjatdan ham qidiradi.
- So'zlarni bo'laklab solishtiradi, shuning uchun «hujjat» deb so'rasangiz, «hujjatlarni» ham topiladi.

## O'rnatish

Python 3.10 yoki undan yangisi kerak.

```bash
git clone https://github.com/Maxmududi/qwen-uz-rag.git
cd qwen-uz-rag
pip install -r requirements.txt
```

Qidiruvni API kalitisiz sinab ko'ring:

```bash
python qwen_uz_rag.py --search-only "Kitob necha kunga beriladi?"
```

## Qwen bilan ishlatish

[Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/)'dan API kaliti oling:

```bash
export DASHSCOPE_API_KEY="kalitingiz"      # Windows PowerShell: $env:DASHSCOPE_API_KEY="kalitingiz"
python qwen_uz_rag.py "Kitob necha kunga beriladi?"
```

O'z hujjatlaringizni `docs` papkasiga qo'ying yoki `--docs papka` deb ko'rsating.

### Telegram bot

[@BotFather](https://t.me/BotFather)'dan token oling:

```bash
export TELEGRAM_BOT_TOKEN="tokeningiz"
python telegram_bot.py
```

### Sozlamalar

| O'zgaruvchi | Vazifasi | Standart qiymat |
|---|---|---|
| `DASHSCOPE_API_KEY` | Model Studio kaliti | yo'q |
| `QWEN_MODEL` | Model nomi | `qwen4-max` |
| `QWEN_BASE_URL` | API manzili | Singapur regioni |
| `TELEGRAM_BOT_TOKEN` | Telegram bot tokeni | yo'q |
| `DOCS_DIR` | Telegram bot uchun hujjatlar papkasi | `docs` |

`QWEN_BASE_URL` orqali o'z serveringizdagi OpenAI bilan mos Qwen'ga ham ulansa bo'ladi (masalan, vLLM). Kalit talab qilinmasa, `DASHSCOPE_API_KEY` ga istalgan matn yozing.

## Cheklovlar

- Loyiha boshlang'ich bosqichda. Qidiruv va so'rov tuzilishi avtomatik testlardan o'tgan, haqiqiy Qwen API bilan javob sifati hali baholanmagan.
- PDF va Word fayllarini o'qimaydi, ularni avval matnga aylantiring.
- Model xato qilishi mumkin, muhim javoblarni manbadan tekshiring.
- Savol va topilgan parchalar API xizmatiga yuboriladi. Shaxsiy ma'lumotlar bor hujjatlarni ishlatmang yoki modelni o'z serveringizda ishga tushiring.

## Testlar

```bash
pip install pytest
pytest
```

## English

`qwen-uz-rag` answers questions from a folder of Uzbek `.txt` and `.md` files. It finds the relevant passages, sends only those to a Qwen model through the OpenAI-compatible API, and lists the sources. If nothing relevant is found, the model is not called.

Search is built for Uzbek: it treats apostrophe variants as the same letter, matches Cyrillic questions against Latin documents, and compares character n-grams so that suffixed word forms still match.

```bash
pip install -r requirements.txt
python qwen_uz_rag.py --search-only "Kitob necha kunga beriladi?"   # no API key needed
export DASHSCOPE_API_KEY="your-key"
python qwen_uz_rag.py "Kitob necha kunga beriladi?"
```

Status: early version. Retrieval and request building are covered by tests; answer quality with the live API has not been evaluated yet.

## Litsenziya

MIT
