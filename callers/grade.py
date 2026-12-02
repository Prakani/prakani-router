"""Graders: (item, response text) -> score in [0, 1] and the extracted answer.

Binary for every task except translation, which gets chrF (character 6-gram F-score, beta 2) as a soft score.
"""

import hashlib
import json
import os
import re
import string
from collections import Counter

from sources import LETTERS


def last_answer_line(text: str):
    m = re.findall(r"answer\s*[:：]\s*\**\s*(.+)", text or "", flags=re.I)
    return m[-1].strip().strip("*").strip() if m else None


def last_line(text: str) -> str:
    lines = (text or "").strip().splitlines()
    return lines[-1] if lines else ""


def norm(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def grade_mcq(item, text):
    ans = last_answer_line(text)
    letters = LETTERS[: len(item["options"])]
    got = None
    if ans:
        m = re.match(rf"\(?([{letters}])\b", ans.strip(), flags=re.I)
        got = m.group(1).upper() if m else None
    if got is None:  # fallback: last "(X)" or "X." in the reply
        m = re.findall(rf"\(([{letters}])\)|\b([{letters}])\.", text or "")
        got = (m[-1][0] or m[-1][1]) if m else None
    return float(got == item["answer"]), got


def grade_label(item, text):
    ans = last_answer_line(text) or last_line(text)
    a = norm(ans or "")
    # longest label first, so "not wrong" is not read as "wrong"
    got = next((l for l in sorted(item["labels"], key=len, reverse=True) if re.search(rf"\b{re.escape(norm(l))}\b", a)),
               None)
    return float(got == item["answer"]), got


def _boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k]
    return None


SCALE = re.compile(r"\b(hundred|thousand|million|billion|trillion|[kmb]n?)\b", re.I)


def norm_math(s: str, scale: bool = False) -> str:
    """Words after a number are dropped ("200 days" -> 200), except scale words ("759 million"), which change the
    value. scale=True drops those too: only for FinQA, whose gold answers are numbers in the table's own unit."""
    s = (s or "").strip().strip("$").strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(left|right|,|!|;|displaystyle)", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace("\\$", "").replace("\\%", "").replace("%", "").replace("$", "").replace(",", "")
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)  # \frac14 -> \frac{1}{4}
    s = re.sub(r"\\frac\{([^{}]+)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", s)
    m = re.fullmatch(r"(-?[\d.]+)\s*([a-zA-Z][a-zA-Z\s]*)", s.strip())
    if m and (scale or not SCALE.search(m.group(2))):
        s = m.group(1)
    s = re.sub(r"^[a-z]\s*=\s*", "", s.strip())
    return s.replace(" ", "").rstrip(".")


def _to_number(s: str):
    m = re.fullmatch(r"-?\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        v = float(m.group(1)) / float(m.group(2))
        return -v if s.startswith("-") else v
    m = re.fullmatch(r"(-?[\d.]+)/(-?[\d.]+)", s)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    try:
        return float(s)
    except ValueError:
        return None


def math_equal(a: str, b: str, scale: bool = False) -> bool:
    a, b = norm_math(a, scale), norm_math(b, scale)
    if a == b:
        return True
    x, y = _to_number(a), _to_number(b)
    if x is not None and y is not None:
        return abs(x - y) <= 1e-6 * max(1.0, abs(y)) or (abs(y) > 1 and abs(x - y) < 0.01 * abs(y) and "." in b)
    return False


def grade_math(item, text):
    got = _boxed(text or "") or last_answer_line(text)
    if got is None:  # fallback: last number in the reply
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text or "")
        got = nums[-1] if nums else None
    # a few gold answers list alternatives: "080 or 081 (both were accepted)"
    gold = re.sub(r"\s+\([a-zA-Z][a-zA-Z ,]*\)\s*$", "", item["answer"])  # trailing note: "(both were accepted)"
    golds = re.split(r"\s+or\s+", gold) if " or " in gold else [gold]
    scale = item["source"] == "finqa"
    return float(got is not None and any(math_equal(got, g, scale) for g in golds)), got


def token_f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def grade_short(item, text):
    got = last_answer_line(text) or last_line(text)
    golds = item["answer"]
    if item["source"] == "narrativeqa":  # free-form answers: correct when token F1 >= 0.5 against any reference
        return float(max(token_f1(got or "", g) for g in golds) >= 0.5), got
    n = norm(got or "")
    return float(any(norm(g) == n or (norm(g) and re.search(rf"\b{re.escape(norm(g))}\b", n)) for g in golds)), got


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    hyp, ref = " ".join((hyp or "").split()), " ".join((ref or "").split())
    precs, recs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        m = sum((h & r).values())
        precs.append(m / sum(h.values()))
        recs.append(m / sum(r.values()))
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def grade_translate(item, text):
    return chrf((text or "").strip(), item["answer"]), None


def grade_chess(item, text):
    ans = last_answer_line(text) or ""
    m = re.search(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", ans.lower())
    got = m.group(1) if m else None
    return float(got == item["answer"].lower()), got


CODE_GRADES = "data/code_grades/code_grades.jsonl"
_code_grades = None


def response_key(item_id, text):
    return item_id + ":" + hashlib.sha1((text or "").encode()).hexdigest()[:16]


def grade_code(item, text):
    """Code is graded by running its tests in the sandbox (callers/run_code.py), never here: this looks the result
    up by response. None until the sandbox has run it."""
    global _code_grades
    if _code_grades is None:
        _code_grades = {}
        if os.path.exists(CODE_GRADES):
            for l in open(CODE_GRADES):
                r = json.loads(l)
                _code_grades[r["key"]] = r["score"]
    return _code_grades.get(response_key(item["id"], text)), None


GRADERS = {"mcq": grade_mcq, "label": grade_label, "math": grade_math, "short": grade_short,
           "translate": grade_translate, "chess": grade_chess,
           "code": grade_code}


def grade(item, text):
    score, got = GRADERS[item["task"]](item, text)
    return {"score": None if score is None else round(score, 4), "extracted": got}
