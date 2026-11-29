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


def translate_online(odia_text: str, timeout: float = 15.0):
    """Optional online fallback using Google Translate (via the
    `deep-translator` package). Returns the English text, or None if the
    package is missing, there is no internet, or the service fails, so the
    caller can fall back safely."""
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        return None

    import concurrent.futures

    def _call():
        return GoogleTranslator(source="or", target="en").translate(odia_text[:4500])

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            out = ex.submit(_call).result(timeout=timeout)
    except Exception:
        return None
    out = (out or "").strip()
    return out or None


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
        return "Translation unavailable (not in dictionary and online translation failed)"

    return "Translation unavailable (text not recognized confidently)"
