import unicodedata
import re
from typing import Tuple, List
from src.schema import QualityFlagType, LanguageData

def normalize_and_analyze_text(raw_text: str) -> Tuple[str, LanguageData, List[QualityFlagType]]:
    if not raw_text:
        return "", LanguageData(), []
        
    flags = []
    if "\ufffd" in raw_text:
        flags.append(QualityFlagType.UNICODE_REPLACEMENT_CHARACTER)
        
    # Unicode normalization (NFC)
    text = unicodedata.normalize('NFC', raw_text)
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    
    # Script detection — deterministic from Unicode block ranges
    SCRIPT_RANGES = [
        ("Devanagari", r'[\u0900-\u097F]'),
        ("Latin",      r'[a-zA-Z\u00C0-\u024F]'),
        ("Arabic",     r'[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]'),
        ("Telugu",     r'[\u0C00-\u0C7F]'),
        ("Tamil",      r'[\u0B80-\u0BFF]'),
        ("Kannada",    r'[\u0C80-\u0CFF]'),
        ("Bengali",    r'[\u0980-\u09FF]'),
        ("Gujarati",   r'[\u0A80-\u0AFF]'),
        ("Malayalam",  r'[\u0D00-\u0D7F]'),
        ("Gurmukhi",   r'[\u0A00-\u0A7F]'),
        ("Odia",       r'[\u0B00-\u0B7F]'),
        ("CJK",        r'[\u4E00-\u9FFF\u3400-\u4DBF]'),
        ("Thai",       r'[\u0E00-\u0E7F]'),
        ("Cyrillic",   r'[\u0400-\u04FF]'),
    ]
    
    scripts = []
    for script_name, pattern in SCRIPT_RANGES:
        if re.search(pattern, raw_text):
            scripts.append(script_name)
    
    # Language hints from scripts (best-effort, not authoritative)
    SCRIPT_LANG_MAP = {
        "Devanagari": "hi", "Latin": "en", "Arabic": "ar",
        "Telugu": "te", "Tamil": "ta", "Kannada": "kn",
        "Bengali": "bn", "Gujarati": "gu", "Malayalam": "ml",
        "Gurmukhi": "pa", "Odia": "or",
    }
    detected = []
    for s in scripts:
        lang = SCRIPT_LANG_MAP.get(s)
        if lang and lang not in detected:
            detected.append(lang)
    
    mixed = len(scripts) > 1
    
    # Primary = first non-Latin script if any, else Latin, else None
    primary = None
    for s in scripts:
        if s != "Latin":
            primary = SCRIPT_LANG_MAP.get(s)
            break
    if primary is None and "Latin" in scripts:
        primary = "en"
    
    language = LanguageData(
        primary=primary,
        detected=detected,
        mixed=mixed,
        scripts=scripts
    )
    
    return text, language, flags
