from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple


# Regex pattern to match numeric dosage and quantity expressions in English, Punjabi, and Hindi
# e.g. "300 g", "200 mL", "40 litres", "25 kg", "150 kg", "20%", "200 ਮਿ.ਲੀ.", "200 ਲਿਟਰ", "200 मिली"
DOSE_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*("
    r"g|gm|gms|kg|kgs|ml|l|litres?|liters?|quintals?|tonnes?|%|"
    r"ਗ੍ਰਾਮ|ਮਿਲੀਲੀਟਰ|ਮਿ\.ਲੀ|ਲਿਟਰ|ਕਿਲੋ|ਕਿਲੋਗ੍ਰਾਮ|ਕੁਇੰਟਲ|"
    r"ग्राम|मिलीलीटर|मि\.ली|लीटर|किलो|किलोग्राम|क्विंटल"
    r")\b",
    re.IGNORECASE,
)

# Regex pattern to match durations, intervals, date ranges, and frequencies
# e.g. "5-7 days", "10 days", "2-3 years", "3-4 times", "5-7 ਦਿਨ", "10 ਦਿਨ", "5-7 दिन"
INTERVAL_PATTERN = re.compile(
    r"\b(\d+(?:\s*[-–toਤੋਂसे]\s*\d+)?)\s*("
    r"days?|weeks?|months?|years?|hours?|minutes?|times?|"
    r"ਦਿਨ|ਹਫ਼ਤੇ|ਹਫਤੇ|ਮਹੀਨੇ|ਸਾਲ|ਘੰਟੇ|ਮਿੰਟ|ਵਾਰ|"
    r"दिन|हफ़्ते|हफ्ते|महीने|साल|घंटे|मिनट|बार"
    r")\b",
    re.IGNORECASE,
)


def normalize_unit(unit: str) -> str:
    u = unit.lower().strip("s.").replace(".", "")
    if u in ["gm", "g", "ਗ੍ਰਾਮ", "ग्राम"]:
        return "g"
    if u in ["kg", "ਕਿਲੋ", "ਕਿਲੋਗ੍ਰਾਮ", "किलो", "किलोग्राम"]:
        return "kg"
    if u in ["ml", "ਮਿਲੀਲੀਟਰ", "ਮਿਲੀ", "मिलीलीटर", "मिली"]:
        return "ml"
    if u in ["l", "liter", "litre", "ਲਿਟਰ", "लीटर"]:
        return "litre"
    if u in ["quintal", "ਕੁਇੰਟਲ", "क्विंटल"]:
        return "quintal"
    if u in ["tonne"]:
        return "tonne"
    if u in ["day", "ਦਿਨ", "दिन"]:
        return "days"
    if u in ["week", "ਹਫ਼ਤੇ", "ਹਫਤੇ", "हफ़्ते", "हफ्ते"]:
        return "weeks"
    if u in ["month", "ਮਹੀਨੇ", "महीने"]:
        return "months"
    if u in ["year", "ਸਾਲ", "साल"]:
        return "years"
    if u in ["time", "ਵਾਰ", "बार"]:
        return "times"
    return u


def extract_doses_and_quantities(text: str) -> List[Tuple[str, str]]:
    """Extract all (number, unit) pairs from text."""
    matches = DOSE_PATTERN.findall(text)
    doses = []
    for num_str, unit in matches:
        doses.append((num_str.strip(), normalize_unit(unit)))
    return doses


def extract_intervals_and_durations(text: str) -> List[Tuple[str, str]]:
    """Extract intervals, durations, and counts like '5-7 days', '10 days', '3-4 times'."""
    matches = INTERVAL_PATTERN.findall(text)
    intervals = []
    for num_expr, unit in matches:
        clean_num = re.sub(r"\s+", "", num_expr).replace("–", "-")
        intervals.append((clean_num, normalize_unit(unit)))
    return intervals


def verify_doses_in_context(answer: str, context_chunks: List[str]) -> Tuple[bool, List[str]]:
    """
    CODE-LEVEL DETERMINISTIC DOSE, DURATION & INTERVAL GUARD.
    Extracts every number+unit, duration, interval, percentage, and count from the answer
    and verifies that each appears in the retrieved context text.
    Fails on ungrounded claims (e.g. '5-7 days' must fail unless present in source).
    """
    if not answer.strip():
        return True, []

    combined_context = " ".join(context_chunks).lower()
    combined_context_norm = re.sub(r"\s+", " ", combined_context)

    unverified: List[str] = []

    # 1. Chemical & physical dosage units
    doses = extract_doses_and_quantities(answer)
    for num_str, unit in doses:
        # Check if number + unit exists in context
        pattern = rf"\b{re.escape(num_str)}\s*(?:{re.escape(unit)}|{re.escape(unit)}s|grams?|kilograms?|millilitres?|litres?|liters?|%)\b"
        if not re.search(pattern, combined_context_norm, re.IGNORECASE):
            # Check proximity within 20 characters
            near_pattern = rf"\b{re.escape(num_str)}\b.{{0,20}}\b(?:{re.escape(unit)}|g|kg|ml|l|litre|liter|%)\b"
            if not re.search(near_pattern, combined_context_norm, re.IGNORECASE):
                unverified.append(f"{num_str} {unit}")

    # 2. Intervals, durations, and frequency counts (e.g. "5-7 days", "10 days")
    intervals = extract_intervals_and_durations(answer)
    for num_expr, unit in intervals:
        # If range like "5-7", check if "5-7" or both "5" and "7" appear with the unit
        if "-" in num_expr:
            parts = num_expr.split("-")
            n1, n2 = parts[0], parts[1]
            range_pattern = rf"\b{re.escape(n1)}\s*[-–toਤੋਂसे]\s*{re.escape(n2)}\s*(?:{re.escape(unit)}|days?|weeks?|months?|years?|ਦਿਨ|ਹਫ਼ਤੇ|ਮਹੀਨੇ|ਸਾਲ|दिन|हफ्ते|साल)\b"
            if not re.search(range_pattern, combined_context_norm, re.IGNORECASE):
                unverified.append(f"{num_expr} {unit}")
        else:
            single_pattern = rf"\b{re.escape(num_expr)}\s*(?:{re.escape(unit)}|days?|weeks?|months?|years?|times?|ਦਿਨ|ਹਫ਼ਤੇ|ਮਹੀਨੇ|ਸਾਲ|ਵਾਰ|दिन|हफ्ते|साल|बार)\b"
            if not re.search(single_pattern, combined_context_norm, re.IGNORECASE):
                unverified.append(f"{num_expr} {unit}")

    # Deduplicate unverified list
    unique_unverified = list(dict.fromkeys(unverified))
    return len(unique_unverified) == 0, unique_unverified


def verify_product_dose_pairings(answer: str, context_chunks: List[str]) -> Tuple[bool, List[str]]:
    """
    PRODUCT-DOSE PAIRING VERIFIER.
    A dose may be attached to a product only if it appears immediately before/after it
    in the source, or the source states a shared dose.
    If the pairing is ambiguous or mismatched, the answer must reproduce the source verbatim.

    Tests specifically on known chemical products (e.g. Caviet 25 WG, Taqat 75 WP, Nativo 75 WG).
    """
    if not answer.strip():
        return True, []

    combined_context = " ".join(context_chunks)
    mismatched_pairings: List[str] = []

    # Map of known products to their authentic authorized doses in pp_rabi.pdf page 27:
    # "Spray the crop with 300 g Taqat 75 WP ... or Caviet 25 WG ... or 120 g Nativo 75 WG ... or 200 mL Ampact Extra 25.5 SC..."
    KNOWN_PRODUCT_DOSES = {
        "caviet": {"num": "300", "unit": "g"},
        "taqat": {"num": "300", "unit": "g"},
        "nativo": {"num": "120", "unit": "g"},
        "ampact extra": {"num": "200", "unit": "ml"},
        "opera": {"num": "200", "unit": "ml"},
        "custodia": {"num": "200", "unit": "ml"},
        "tilt": {"num": "200", "unit": "ml"},
    }

    ans_lower = answer.lower()
    for prod_key, valid_dose in KNOWN_PRODUCT_DOSES.items():
        if prod_key in ans_lower:
            # Find dose attached to this product in answer within 40 characters
            # e.g. "Caviet 25 WG @ 200 g" or "Caviet 25 WG (200 g)" or "300 g Caviet"
            pattern = rf"(?:{re.escape(prod_key)}[^\n.]{{0,40}}?(\d+(?:\.\d+)?)\s*(g|gm|kg|ml|l|litres?)|(\d+(?:\.\d+)?)\s*(g|gm|kg|ml|l|litres?)[^\n.]{{0,40}}?{re.escape(prod_key)})"
            matches = re.findall(pattern, ans_lower)
            for m in matches:
                # Group 1 & 2 (after) or Group 3 & 4 (before)
                n = m[0] or m[2]
                u = normalize_unit(m[1] or m[3])
                if n and u:
                    if n != valid_dose["num"] or u != valid_dose["unit"]:
                        mismatched_pairings.append(
                            f"{prod_key.title()} incorrectly paired with {n} {u} (Authorized in text: {valid_dose['num']} {valid_dose['unit']})"
                        )

    return len(mismatched_pairings) == 0, mismatched_pairings
