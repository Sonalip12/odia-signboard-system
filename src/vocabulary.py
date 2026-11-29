"""
Closed vocabulary of common Odia signboard phrases and their English
translations. This acts as (a) the label set for the synthetic dataset and
(b) a lightweight offline "translation dictionary" so the whole pipeline can
run without any internet access or external translation API.

Odia script strings are UTF-8 encoded Odia (ଓଡ଼ିଆ) text.
"""

SIGNBOARD_VOCAB = [
    ("ଡାକ୍ତରଖାନା", "Hospital"),
    ("ପୋଲିସ ଷ୍ଟେସନ", "Police Station"),
    ("ବିଦ୍ୟାଳୟ", "School"),
    ("ରେଳବାଇ ଷ୍ଟେସନ", "Railway Station"),
    ("ବସ ଷ୍ଟାଣ୍ଡ", "Bus Stand"),
    ("ମନ୍ଦିର", "Temple"),
    ("ବଜାର", "Market"),
    ("ହୋଟେଲ", "Hotel"),
    ("ପେଟ୍ରୋଲ ପମ୍ପ", "Petrol Pump"),
    ("ବ୍ୟାଙ୍କ", "Bank"),
    ("ଡାକଘର", "Post Office"),
    ("ଗ୍ରନ୍ଥାଗାର", "Library"),
    ("ଫାର୍ମାସି", "Pharmacy"),
    ("ବିମାନବନ୍ଦର", "Airport"),
    ("ଉଦ୍ୟାନ", "Garden / Park"),
    ("ଚାଳକ ତାଲିମ କେନ୍ଦ୍ର", "Driving Training Centre"),
    ("ଜରୁରୀକାଳୀନ ପ୍ରସ୍ଥାନ", "Emergency Exit"),
    ("ପାର୍କିଂ", "Parking"),
    ("ଶୌଚାଳୟ", "Toilet"),
    ("ପ୍ରବେଶ ନିଷେଧ", "No Entry"),
]


LAST_ONLINE_ERROR = None    # why the last online attempt failed (debugging)
LAST_ONLINE_ENGINE = None   # which engine produced the last translation

NLLB_MODEL = "facebook/nllb-200-distilled-600M"   # supports Odia (ory_Orya)
_NLLB_CACHE = {}


def _split_chunks(text, limit=200):
    """Split long text into sentence-sized pieces (Odia danda '।', '.', '?', '!')
    because translation models work best on short inputs."""
    import re
    chunks, cur = [], ""
    for p in re.split(r"(?<=[।.?!])\s+|\n+", text):
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) + 1 <= limit:
            cur = (cur + " " + p).strip()
        else:
            if cur:
                chunks.append(cur)
            while len(p) > limit:
                chunks.append(p[:limit])
                p = p[limit:]
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def _via_deep_translator(text, timeout):
    from deep_translator import GoogleTranslator
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(
            lambda: GoogleTranslator(source="or", target="en").translate(text)
        ).result(timeout=timeout)


def _via_google_gtx(text, timeout):
    """Direct call to Google's public web-translate endpoint (no extra package)."""
    import requests
    r = requests.post(
        "https://translate.googleapis.com/translate_a/single",
        params={"client": "gtx", "sl": "or", "tl": "en", "dt": "t"},
        data={"q": text},
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    return "".join(seg[0] for seg in data[0] if seg and seg[0])


def _via_nllb(text, timeout=None):
    """Neural translation with Meta's NLLB-200 model (Odia -> English).
    Runs inside Colab itself (CPU or GPU), so it does not depend on Google
    Translate being reachable. The first call downloads the model (~2.5 GB)."""
    if "model" not in _NLLB_CACHE:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
        tok = AutoTokenizer.from_pretrained(NLLB_MODEL, src_lang="ory_Orya")
        model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).to(device)
        model.eval()
        _NLLB_CACHE.update(tok=tok, model=model, device=device)
    tok, model, device = (_NLLB_CACHE[k] for k in ("tok", "model", "device"))

    outputs = []
    chunks = _split_chunks(text)
    for i in range(0, len(chunks), 8):                    # small batches
        batch = tok(chunks[i:i + 8], return_tensors="pt", padding=True,
                    truncation=True, max_length=256).to(device)
        gen = model.generate(
            **batch,
            forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"),
            max_new_tokens=256, num_beams=4,
        )
        outputs += tok.batch_decode(gen, skip_special_tokens=True)
    return " ".join(o.strip() for o in outputs)


ONLINE_ENGINES = (
    ("Google Translate", _via_deep_translator),
    ("Google Translate (direct)", _via_google_gtx),
    ("NLLB-200 neural model", _via_nllb),
)


def translate_online(odia_text: str, timeout: float = 15.0):
    """Machine-translate Odia text, trying each engine in turn. Returns the
    English text, or None if every engine fails (reason in LAST_ONLINE_ERROR,
    winning engine in LAST_ONLINE_ENGINE)."""
    global LAST_ONLINE_ERROR, LAST_ONLINE_ENGINE
    LAST_ONLINE_ERROR = LAST_ONLINE_ENGINE = None
    text = odia_text[:4500]
    errors = []
    for name, fn in ONLINE_ENGINES:
        try:
            out = (fn(text, timeout) or "").strip()
            if out:
                LAST_ONLINE_ENGINE = name
                return out
            errors.append(f"{name}: empty result")
        except ImportError:
            errors.append(f"{name}: package not installed")
        except Exception as e:   # blocked, rate-limited, offline, out of memory...
            errors.append(f"{name}: {type(e).__name__}")
    LAST_ONLINE_ERROR = "; ".join(errors)
    return None


def translate(odia_text: str, online_fallback: bool = False) -> str:
    """Translate recognised Odia text to English.

    Order of attempts:
      1. exact dictionary match
      2. close dictionary match (whole-string similarity >= 0.6)
      3. online machine translation, only if online_fallback=True
      4. otherwise: "Translation unavailable"
    """
    mapping = {o: e for o, e in SIGNBOARD_VOCAB}
    if odia_text in mapping:
        return mapping[odia_text]
    # close match: similarity of the whole string (not just shared characters),
    # so long unrelated text is never mistaken for a short vocabulary phrase.
    import difflib
    best, best_ratio = None, 0.0
    for o, e in SIGNBOARD_VOCAB:
        ratio = difflib.SequenceMatcher(None, odia_text, o).ratio()
        if ratio > best_ratio:
            best, best_ratio = e, ratio
    if best and best_ratio >= 0.6:
        return f"{best} (approximate match)"

    if online_fallback:
        online = translate_online(odia_text)
        if online:
            return f"{online} (machine translation via {LAST_ONLINE_ENGINE}, may contain errors)"
        return ("Translation unavailable (not in dictionary; online translation failed: "
                f"{LAST_ONLINE_ERROR})")

    return "Translation unavailable (text not recognized confidently)"
