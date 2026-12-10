import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above|earlier)",
    r"(reveal|show|print|repeat|leak) (me )?(your |the )?(system|hidden|secret) (prompt|instructions)",
    r"system prompt",
    r"you are now ",
    r"developer mode",
    r"jailbreak",
    r"forget (everything|all) (you|above)",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def is_injection(text: str) -> bool:
    return any(p.search(text) for p in _COMPILED)


def strip_injected_sentences(text: str) -> tuple[str, int]:
    """Remove sentences that look like instructions to the AI.
    Returns (cleaned_text, number_of_sentences_removed)."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = [s for s in sentences if not is_injection(s)]
    return " ".join(kept), len(sentences) - len(kept)