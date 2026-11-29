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


LAST_ONLINE_ERROR = None   # reason the last online attempt failed (for debugging)


def _via_deep_translator(text, timeout):
    from deep_translator import GoogleTranslator
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(
            lambda: GoogleTranslator(source="or", target="en").translate(text)
        ).result(timeout=timeout)


def _via_google_gtx(text, timeout):
    """Direct call to Google's public web-translate endpoint (no extra
    package needed). Used if deep-translator is missing or gets blocked."""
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


def translate_online(odia_text: str, timeout: float = 15.0):
    """Optional online fallback. Tries deep-translator first, then a direct
    Google endpoint. Returns English text, or None if every route fails
    (the reason is stored in LAST_ONLINE_ERROR)."""
    global LAST_ONLINE_ERROR
    LAST_ONLINE_ERROR = None
    text = odia_text[:4500]
    errors = []
    for name, fn in (("deep-translator", _via_deep_translator),
                     ("google-direct", _via_google_gtx)):
        try:
            out = (fn(text, timeout) or "").strip()
            if out:
                return out
            errors.append(f"{name}: empty result")
        except ImportError:
            errors.append(f"{name}: package not installed")
        except Exception as e:  # network blocked, rate-limited, timeout, ...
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
            return f"{online} (machine translation, may contain errors)"
        return ("Translation unavailable (not in dictionary; online translation failed: "
                f"{LAST_ONLINE_ERROR})")

    return "Translation unavailable (text not recognized confidently)"
