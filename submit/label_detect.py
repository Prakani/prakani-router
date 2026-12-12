"""Fixed-label query detector for step 1 (Prakani Router 1.2 candidate).

Returns the query's explicit answer set (e.g. ["yes", "no"]) when the query itself asks for one answer from a short
list of words, else None. Only explicit instructions count: "yes or no", "true or false", "one of: a, b, c",
"answer with 'x' or 'y'", "(yes/no/maybe)". A query without such an instruction, or one that asks for several
answers, code, or an extra answer outside the list, is left to the router.

The patterns are written from ordinary English answer instructions and checked on our own items only
(eval/label_detect_check.py); no RouterArena query, template or config was read to write or tune them.
"""
import re

MAX_LABELS = 5
MAX_WORDS = 3  # per label
TAIL_CHARS = 600  # answer instructions sit at the end of a query, not inside its passage

_W = r"[A-Za-z][A-Za-z\-]*(?: [A-Za-z][A-Za-z\-]*){0,2}"  # a label: one to three words
_SENT = r"[^.\n?!;]{1,160}"  # the rest of the sentence

_PATTERNS = [
    # "one of: a, b, c" / "one of the following: a, b or c" / "one of [a, b]" / "<one of: a, b>"
    re.compile(rf"\bone of(?: the following)?(?: \w+)?\s*[:\(\[]\s*(?P<body>[^\n\)\]>.?!;]{{1,160}})", re.I),
    # a slash list in brackets after an answer word: "Reply with one word (yes/no/maybe)", "Final answer (A / B):"
    re.compile(rf"\b(?:answer|reply|respond|output|label|choose|select|one word)\b[^.\n?!;]{{0,40}}?"
               rf"[\(\[]\s*(?P<body>{_W}(?:\s*/\s*{_W}){{1,4}})\s*[\)\]]", re.I),
    # "answer with 'x' or 'y'", "respond with x, y or z only", "reply yes or no"
    re.compile(rf"\b(?:answer|respond|reply|output|say)(?: only| just)?(?: (?:with|using))?"
               rf"(?: either| exactly| only| just)?(?: the word| one word| one of)?\s*:?\s*(?P<body>{_SENT})", re.I),
    # "choose between x and y", "select from x, y or z", "pick one of x or y"
    re.compile(rf"\b(?:choose|pick|select)(?: only| just)? (?:between|from|one of|either)\s*:?\s*(?P<body>{_SENT})", re.I),
    # "classify it as x or y", "label the sentence as x, y or z"
    re.compile(rf"\b(?:classify|label)(?: it| this| the \w+)? as\s*:?\s*(?P<body>{_SENT})", re.I),
]
_COMMON = [("yes", "no", "maybe"), ("yes", "no"), ("true", "false")]
_FILLER = {"only", "please", "nothing else", "exactly"}
_STOP = {"the", "a", "an", "explain", "why", "your", "answer", "reasoning", "it", "this", "that", "not", "one word",
         "the following", "following", "below", "above"}
# the query wants several answers, a program, or an answer outside the list: not a single fixed-label choice
_VETO = re.compile(r"\b(?:list of (?:\w+ ){0,2}(?:words|answers|labels|items|values)|for each|each of the|separated by|comma-separated|sample input|standard input|"
                   r"otherwise|else reply|if\b[^.\n]{0,160}\bthen\s+(?:reply|answer|respond|say|output|write))\b|```", re.I)
_CUT = re.compile(r"[,]?\s+(?:and |then |to )?(?:give|explain|justify|write|put|provide|show|nothing|no other|"
                  r"without|based on|depending|according|followed|because|with no|with an?)\b.*", re.I)


def _split(body: str):
    body = _CUT.sub("", body)
    parts = re.split(r"\s*(?:/|\||,|\bor\b|\band\b)\s*", body)
    out = []
    for p in parts:
        x = p.strip(" \"'“”‘’`*<>()[]:")  # the label as the query writes it (answers use this form)
        x = re.sub(r"\s+(?:only|please|exactly)$", "", x, flags=re.I).strip(" \"'“”‘’`*<>()[]:")
        x = re.sub(r"^(?:as|with|from|either|be|is|to|the word|the label)\s+", "", x, flags=re.I)  # "answer as yes, or no"
        if x and x.lower() not in _FILLER:
            out.append(x)
    return out


def _ok(labels):
    labels = [x.lower() for x in labels]
    return (2 <= len(labels) <= MAX_LABELS and len(set(labels)) == len(labels)
            and all(len(x) >= 2 and len(x.split()) <= MAX_WORDS and x not in _STOP and re.fullmatch(r"[a-z][a-z\- ]*", x)
                    for x in labels))


def detect(query: str):
    """The explicit answer set of a fixed-label query, as the query writes the labels, in the query's order (the
    answer is returned in that surface form); None if there is none."""
    tail = query[-TAIL_CHARS:]
    if _VETO.search(tail):
        return None
    found = []  # (start, end, labels)
    for pat in _PATTERNS:
        for m in pat.finditer(tail):
            labels = _split(m.group("body"))
            if _ok(labels):
                found.append((m.start(), m.end(), labels))
    # the familiar sets written as a phrase: "Answer yes or no.", "yes, no or maybe", "True/False"
    for c in _COMMON:
        phrase = r"\b" + r"\s*(?:,|/|\bor\b|, or\b)\s*".join(c) + r"\b"
        for m in re.finditer(phrase, tail, re.I):
            found.append((m.start(), m.end(), [w for w in re.findall(r"[A-Za-z]+", m.group(0)) if w.lower() != "or"]))
    # drop matches inside a longer one ("yes, no" inside "one of: yes, no, maybe"), then take the last instruction
    keep = [f for f in found if not any(g is not f and g[0] <= f[0] and f[1] <= g[1] and len(g[2]) >= len(f[2])
                                        and (g[1] - g[0]) > (f[1] - f[0]) for g in found)]
    if not keep:
        return None
    return max(keep, key=lambda x: (x[0], len(x[2])))[2]
