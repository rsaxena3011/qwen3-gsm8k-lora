"""Answer extraction and scoring for GSM8K.

The rule is fixed before any run: the answer is the text after the
final ####, stripped. No match if #### is absent. No whole-output
matching, no substring matching.

Normalization before comparison: strip dollar signs and commas,
collapse whitespace, and compare numbers by value (so 72, 72.0 and
$72 all count as the same answer). A value that cannot be read as
a number never matches.
"""

import re
from decimal import Decimal, InvalidOperation

MARKER = "####"


def extract_answer(text):
    """Return the text after the final ####, or None if absent."""
    if text is None:
        return None
    if MARKER not in text:
        return None
    return text.split(MARKER)[-1].strip() or None


def normalize_answer(raw):
    """Return a Decimal for a readable numeric answer, else None.

    Accepts trailing sentence punctuation, a leading plus sign,
    surrounding parentheses, and a leading or trailing dollar
    sign, in any combination (for example "(72.)" or "$+72").
    Stripping loops until nothing changes, so combined forms
    are handled. Commas are accepted only in valid thousands
    groups (1,200 but not 7,2). Internal spaces are rejected,
    so "7 2" never scores as 72.
    """
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if any(char.isspace() for char in cleaned):
        return None
    changed = True
    while changed:
        changed = False
        stripped = cleaned.rstrip(".!?")
        if stripped != cleaned:
            cleaned = stripped
            changed = True
        stripped = cleaned.lstrip("(")
        if stripped != cleaned:
            cleaned = stripped
            changed = True
        stripped = cleaned.rstrip(")")
        if stripped != cleaned:
            cleaned = stripped
            changed = True
        stripped = cleaned.lstrip("+")
        if stripped != cleaned:
            cleaned = stripped
            changed = True
        stripped = cleaned.strip("$")
        if stripped != cleaned:
            cleaned = stripped
            changed = True
    if not cleaned:
        return None
    if not re.fullmatch(r"-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?", cleaned):
        return None
    try:
        return Decimal(cleaned.replace(",", ""))
    except InvalidOperation:
        return None


def score_prediction(prediction, gold_answer):
    """Score one prediction against a gold GSM8K answer string.

    Returns a dict with:
      extracted: the raw text after ####, or None
      correct: True when the normalized values are equal
      extraction_failed: True when no #### was found
    """
    extracted = extract_answer(prediction)
    if extracted is None:
        return {"extracted": None, "correct": False, "extraction_failed": True}
    pred_value = normalize_answer(extracted)
    gold_value = normalize_answer(extract_answer(gold_answer))
    correct = pred_value is not None and gold_value is not None and pred_value == gold_value
    return {"extracted": extracted, "correct": correct, "extraction_failed": False}


def strip_calculator_annotations(answer):
    """Remove <<...>> calculator annotations from a gold answer.

    Training text and few-shot examples use the cleaned form, so
    the model learns to write plain reasoning and the eval prompt
    matches the training format. Scoring never uses this function.
    Scoring always uses the #### value.
    """
    return re.sub(r"<<[^>]*>>", "", answer)
