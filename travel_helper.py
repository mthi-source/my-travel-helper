"""travel_helper.py - Module xu ly NLP cho MyTravelHelper.

Tat ca model deu la model Hugging Face mien phi, chay local tren CPU
thong qua thu vien transformers (khong dung Inference Providers).
"""
from __future__ import annotations

import re

from transformers import pipeline

# --------------------------------------------------------------------------
# Cau hinh model (co the doi sang model khac cung task)
# --------------------------------------------------------------------------
SENTIMENT_MODEL = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
ZEROSHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER_MODEL = "NlpHUST/ner-vietnamese-electra-base"

MODELS = {
    "sentiment": SENTIMENT_MODEL,
    "zero-shot": ZEROSHOT_MODEL,
    "ner": NER_MODEL,
}

HYPOTHESIS_TEMPLATE = "Nội dung này nói về {}."

ASPECTS = ["giá cả", "dịch vụ và nhân viên", "phòng ốc", "đồ ăn", "vị trí và đi lại", "vệ sinh"]

INTENTS = [
    "tìm khách sạn hoặc chỗ ở",
    "đặt vé hoặc phương tiện di chuyển",
    "hỏi lịch trình du lịch",
    "hỏi địa điểm tham quan",
    "hỏi món ăn địa phương",
    "hỏi thời tiết",
    "khiếu nại hoặc phản hồi",
]

TOPICS = [
    "ẩm thực",
    "di chuyển",
    "cảnh quan thiên nhiên",
    "lưu trú",
    "giá cả",
    "dịch vụ và thái độ nhân viên",
    "an toàn",
    "mua quà lưu niệm và đi chợ",
]

# Danh sach dia danh du lich pho bien, bo sung cho NER (gazetteer)
KNOWN_PLACES = [
    "Hà Nội", "Hồ Chí Minh", "TP.HCM", "Sài Gòn", "Đà Nẵng", "Huế", "Hội An",
    "Nha Trang", "Đà Lạt", "Phú Quốc", "Sa Pa", "Hạ Long", "Ninh Bình",
    "Phan Thiết", "Mũi Né", "Vũng Tàu", "Cần Thơ", "Quy Nhơn", "Phong Nha",
    "Côn Đảo", "Hà Giang", "Mộc Châu", "Buôn Ma Thuột", "Hải Phòng",
    "Bangkok", "Tokyo", "Seoul", "Singapore", "Paris", "London",
]

SENTIMENT_VALUE = {"positive": 1, "neutral": 0, "negative": -1}


# --------------------------------------------------------------------------
# Nap model (moi ham tra ve 1 pipeline chay tren CPU)
# --------------------------------------------------------------------------
def load_sentiment():
    return pipeline("text-classification", model=SENTIMENT_MODEL, device=-1)


def load_zeroshot():
    return pipeline("zero-shot-classification", model=ZEROSHOT_MODEL, device=-1)


def load_ner():
    return pipeline(
        "token-classification",
        model=NER_MODEL,
        aggregation_strategy="simple",
        device=-1,
    )


# --------------------------------------------------------------------------
# Tien xu ly
# --------------------------------------------------------------------------
_CLAUSE_PATTERN = re.compile(
    r"(?<=[.!?…])\s+|\n+|;\s*|,?\s+(?=(?:nhưng|tuy nhiên|tuy vậy|but|however)\s)",
    flags=re.IGNORECASE,
)


def split_clauses(text: str) -> list[str]:
    """Tach van ban thanh cac cau/menh de ngan (phuc vu phan tich theo khia canh)."""
    parts = _CLAUSE_PATTERN.split(text.strip())
    return [p.strip(" ,") for p in parts if p and p.strip(" ,")]


# --------------------------------------------------------------------------
# 1. Cam xuc tong the
# --------------------------------------------------------------------------
def _normalize_sentiment(label: str) -> str:
    """Chuan hoa nhan ve positive / neutral / negative (ho tro ca model cham sao)."""
    low = label.lower()
    if "star" in low:
        stars = int(low.split()[0])
        return "negative" if stars <= 2 else "neutral" if stars == 3 else "positive"
    if low in SENTIMENT_VALUE:
        return low
    return low


def predict_sentiment(pipe, text: str) -> dict:
    out = pipe(text, truncation=True, max_length=512)[0]
    return {"label": _normalize_sentiment(out["label"]), "score": float(out["score"])}


# --------------------------------------------------------------------------
# Zero-shot dung chung
# --------------------------------------------------------------------------
def zero_shot(pipe, text: str, labels: list[str], multi_label: bool = False) -> list[dict]:
    res = pipe(
        text,
        candidate_labels=labels,
        hypothesis_template=HYPOTHESIS_TEMPLATE,
        multi_label=multi_label,
    )
    return [{"label": l, "score": float(s)} for l, s in zip(res["labels"], res["scores"])]


# --------------------------------------------------------------------------
# 2. Cam xuc theo khia canh (aspect-based sentiment)
# --------------------------------------------------------------------------
CONJUNCTIONS = ("nhưng", "tuy nhiên", "tuy vậy", "but", "however")


def aspect_sentiment(sent_pipe, zs_pipe, text: str, aspects=ASPECTS, threshold: float = 0.9) -> list[dict]:
    """Voi moi menh de: tim khia canh (zero-shot, cham doc lap tung nhan) roi do cam xuc."""
    rows = []
    clauses = split_clauses(text)
    for i, clause in enumerate(clauses):
        context = clause
        if i > 0 and clause.lower().startswith(CONJUNCTIONS) and len(clause.split()) <= 4:
            context = clauses[i - 1] + " " + clause  # them ngu canh cho menh de bat dau bang 'nhung...'
        scores = zero_shot(zs_pipe, context, list(aspects), multi_label=True)
        matched = [s for s in scores if s["score"] >= threshold][:2] or scores[:1]
        senti = predict_sentiment(sent_pipe, clause)
        for m in matched:
            rows.append(
                {
                    "aspect": m["label"],
                    "clause": clause,
                    "aspect_score": round(m["score"], 3),
                    "sentiment": senti["label"],
                    "sentiment_score": round(senti["score"], 3),
                }
            )
    return rows


def summarize_aspects(rows: list[dict]) -> list[dict]:
    """Gop ket qua theo khia canh: diem trung binh -> nhan tong hop."""
    grouped: dict[str, list[int]] = {}
    for r in rows:
        grouped.setdefault(r["aspect"], []).append(SENTIMENT_VALUE.get(r["sentiment"], 0))
    summary = []
    for aspect, vals in grouped.items():
        avg = sum(vals) / len(vals)
        label = "positive" if avg > 0.25 else "negative" if avg < -0.25 else "neutral/mixed"
        summary.append({"aspect": aspect, "mentions": len(vals), "avg_score": round(avg, 2), "overall": label})
    return sorted(summary, key=lambda d: d["aspect"])


# --------------------------------------------------------------------------
# 3. Phan loai y dinh + trich xuat thuc the
# --------------------------------------------------------------------------
def extract_entities(ner_pipe, text: str) -> list[dict]:
    entities = []
    if ner_pipe is not None:
        for e in ner_pipe(text):
            entities.append(
                {
                    "text": e["word"].replace("_", " ").strip(),
                    "type": e["entity_group"],
                    "score": round(float(e["score"]), 3),
                    "source": "model",
                }
            )
    seen = {e["text"].lower() for e in entities}
    for place in KNOWN_PLACES:
        if place.lower() in seen:
            continue
        if re.search(r"(?<!\w)" + re.escape(place) + r"(?!\w)", text, flags=re.IGNORECASE):
            entities.append({"text": place, "type": "LOC", "score": 1.0, "source": "gazetteer"})
    return entities


_SLOT_PATTERNS = {
    "thời gian": r"(\d+)\s*(ngày|đêm|tuần)",
    "số người": r"(\d+)\s*(người|khách)",
    "ngân sách": r"(\d+[.,]?\d*)\s*(triệu|tr|k|nghìn|đồng|vnd|usd)",
}


def extract_slots(text: str) -> dict:
    slots = {}
    for name, pattern in _SLOT_PATTERNS.items():
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            slots[name] = f"{m.group(1)} {m.group(2)}"
    return slots


def understand_request(zs_pipe, ner_pipe, text: str, intents=INTENTS) -> dict:
    ranked = zero_shot(zs_pipe, text, list(intents), multi_label=False)
    return {
        "intent": ranked[0],
        "top_intents": ranked[:3],
        "entities": extract_entities(ner_pipe, text),
        "slots": extract_slots(text),
    }


# --------------------------------------------------------------------------
# 4. Phat hien chu de
# --------------------------------------------------------------------------
def detect_topics(zs_pipe, text: str, topics=TOPICS, threshold: float = 0.9) -> list[dict]:
    scores = zero_shot(zs_pipe, text, list(topics), multi_label=True)
    picked = [s for s in scores if s["score"] >= threshold]
    return picked or scores[:1]
