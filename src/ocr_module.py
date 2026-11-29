"""
OCR + script/language handling for Odia signboards, using Tesseract's
'ori' (Odia) trained data, with a word-level confidence estimate used to
flag uncertain recognitions. Falls back to English OCR if Odia recognition
returns nothing (handles mixed Odia/English signboards).
"""
import cv2
import numpy as np
import pytesseract
from pytesseract import Output


def _preprocess_for_ocr(img_bgr):
    # The restoration module already denoises, corrects lighting, boosts
    # contrast, and sharpens. Here we only upscale (Tesseract does much
    # better on larger text) and convert to grayscale — aggressive binary
    # thresholding on an already-restored image tends to destroy strokes
    # of the Odia script, which has many conjuncts and curves.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    return gray


def _run_tesseract(proc, lang, psm=7):
    data = pytesseract.image_to_data(
        proc, lang=lang, config=f"--psm {psm}", output_type=Output.DICT
    )
    words, confs = [], []
    for text, conf in zip(data["text"], data["conf"]):
        text = text.strip()
        conf = float(conf)
        if text and conf >= 0:
            words.append(text)
            confs.append(conf)
    full_text = " ".join(words).strip()
    avg_conf = float(np.mean(confs)) if confs else 0.0
    return full_text, avg_conf, list(zip(words, confs))


def _has_odia_glyphs(text):
    # Odia Unicode block: U+0B00 - U+0B7F
    return any("\u0B00" <= ch <= "\u0B7F" for ch in text)


def _odia_only(word_confs, min_conf=40.0):
    """Keep only words that contain Odia glyphs and are reasonably confident
    (drops icon/arrow garbage like '7100' or '`\\' on real signboards)."""
    return [(w, c) for w, c in word_confs
            if _has_odia_glyphs(w) and c >= min_conf]


def recognize(img_bgr, lang="ori"):
    """Odia-first recognition with an English fallback.

    Real signboards are often multi-line or contain icons, so we try several
    Tesseract page-segmentation modes (7 = one line, 6 = text block,
    11 = sparse text), keep only confident Odia words from each, and return
    the candidate with the most recognised Odia text.
    """
    proc = _preprocess_for_ocr(img_bgr)

    best = None  # (score, text, avg_conf, word_confs)
    for psm in (7, 6, 11):
        _, _, wc = _run_tesseract(proc, "ori", psm)
        wc = _odia_only(wc)
        if not wc:
            continue
        text = " ".join(w for w, _ in wc)
        avg = float(np.mean([c for _, c in wc]))
        score = sum(len(w) * c for w, c in wc)
        if best is None or score > best[0]:
            best = (score, text, avg, wc)

    if best is not None:
        _, full_text, avg_conf, word_confs = best
    else:
        # no Odia found: English fallback for English-only signboards
        full_text, avg_conf, word_confs = _run_tesseract(proc, "eng", 7)

    return {
        "recognized_text": full_text,
        "confidence": round(avg_conf, 1),
        "word_confidences": word_confs,
    }


def is_low_confidence(result, threshold=45.0):
    return (not result["recognized_text"]) or result["confidence"] < threshold
