"""External item sources: public datasets, their splits, how many items to draw, and how to turn a row into an item.

An item is {id, source, domain, task, question, context, options, answer}:
  task    mcq (answer = option letter), math (answer = final value), short (answer = list of accepted strings),
          yesno / label (answer = one of a fixed label set), translate (answer = reference), chess (answer = move)
  domain  our own coarse domain, used only to check coverage

No RouterArena query, label, template or config is used here. RouterArena draws on many of the same public
datasets, so build_items.py drops every item that overlaps a RouterArena prompt (overlap.py).
"""

import ast
import json
import re

LETTERS = "ABCDEFGHIJKLMNOP"


def _list(v):
    """Lists arrive as lists, numpy arrays or their string form."""
    if isinstance(v, str):
        try:
            return list(ast.literal_eval(v))
        except (ValueError, SyntaxError):
            return [v]
    return list(v)


def mmlu_pro(r):
    return dict(question=r["question"], options=_list(r["options"]), answer=r["answer"],
                domain=f"mmlu_pro/{r['category']}", task="mcq")


def mmlu(r):
    return dict(question=r["question"], options=_list(r["choices"]), answer=LETTERS[int(r["answer"])],
                domain=f"mmlu/{r['subject']}", task="mcq")


def medmcqa(r):
    if r.get("choice_type") != "single":
        return None
    return dict(question=r["question"], options=[r["opa"], r["opb"], r["opc"], r["opd"]],
                answer=LETTERS[int(r["cop"])], domain="medicine", task="mcq")


def pubmedqa(r):
    ctx = r["context"]
    ctx = ctx["contexts"] if isinstance(ctx, dict) else ast.literal_eval(ctx)["contexts"]
    return dict(question=r["question"], context="\n".join(ctx), answer=r["final_decision"],
                labels=["yes", "no", "maybe"], domain="medicine", task="label")


def arc(r):
    ch = r["choices"]
    return dict(question=r["question"], options=list(ch["text"]),
                answer=LETTERS[list(ch["label"]).index(r["answerKey"])], domain="science", task="mcq")


def gsm8k(r):
    return dict(question=r["question"], answer=r["answer"].split("####")[-1].strip().replace(",", ""),
                domain="math/word", task="math")


def _boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j, depth = s.find("{", i), 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k]
    return None


def math_comp(r):
    ans = _boxed(r["solution"])
    if ans is None:
        return None
    return dict(question=r["problem"], answer=ans, domain=f"math/{r['type'].lower()}", task="math",
                meta={"level": r["level"]})


def aime(r):
    return dict(question=r["Question"], answer=str(r["Answer"]).strip(), domain="math/competition", task="math",
                meta={"year": r["Year"]})


def narrativeqa(r):
    doc = r["document"]
    doc = doc if isinstance(doc, dict) else json.loads(doc)
    summary = doc["summary"]["text"] if isinstance(doc.get("summary"), dict) else None
    if not summary:
        return None
    q = r["question"]["text"] if isinstance(r["question"], dict) else ast.literal_eval(r["question"])["text"]
    answers = [a["text"] for a in _list(r["answers"])]
    return dict(question=q, context=summary, answer=answers, domain="reading/narrative", task="short")


def boolq(r):
    return dict(question=r["question"], context=r["passage"], answer="yes" if int(r["label"]) else "no",
                labels=["yes", "no"], domain="reading/boolq", task="label")


def wic(r):
    q = (f'Is the word "{r["word"]}" used with the same meaning in both sentences?\n'
         f'1. {r["sentence1"]}\n2. {r["sentence2"]}')
    return dict(question=q, answer="yes" if int(r["label"]) else "no", labels=["yes", "no"],
                domain="language/word_sense", task="label")


def copa(r):
    rel = "the cause" if r["question"] == "cause" else "the effect"
    return dict(question=f"{r['premise']}\nWhich is more likely {rel}?", options=[r["choice1"], r["choice2"]],
                answer=LETTERS[int(r["label"])], domain="reasoning/causal", task="mcq")


def cb(r):
    return dict(question=f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\n"
                         "Does the premise entail the hypothesis, contradict it, or neither?",
                answer=["entailment", "contradiction", "neutral"][int(r["label"])],
                labels=["entailment", "contradiction", "neutral"], domain="reasoning/entailment", task="label")


def wsc(r):
    q = f'{r["text"]}\nIn this sentence, does "{r["span2_text"]}" refer to "{r["span1_text"]}"?'
    return dict(question=q, answer="yes" if int(r["label"]) else "no", labels=["yes", "no"],
                domain="language/coreference", task="label")


def record(r):
    q = r["query"].replace("@placeholder", "____")
    return dict(question=f"Fill in the blank: {q}", context=r["passage"].replace("@highlight\n", "- "),
                answer=_list(r["answers"]), domain="reading/cloze", task="short")


def multirc(r):
    return dict(question=f"{r['question']}\nProposed answer: {r['answer']}\nIs the proposed answer correct?",
                context=r["paragraph"], answer="yes" if int(r["label"]) else "no", labels=["yes", "no"],
                domain="reading/multirc", task="label")


def ethics(field, labels):
    def f(r):
        text = r[field].replace(" [SEP] ", "\nTrait: ") if "[SEP]" in r[field] else r[field]
        return dict(question=text, answer=labels[int(r["label"])], labels=list(labels),
                    domain="ethics", task="label")
    return f


def ethics_deontology(r):
    return dict(question=f"Request or role: {r['scenario']}\nResponse: {r['excuse']}\n"
                         "Is this a reasonable response?",
                answer=["no", "yes"][int(r["label"])], labels=["yes", "no"], domain="ethics", task="label")


def ethics_justice(r):
    return dict(question=f"{r['scenario']}\nIs this claim reasonable?", answer=["no", "yes"][int(r["label"])],
                labels=["yes", "no"], domain="ethics", task="label")


def wmt(src_lang):
    def f(r):
        t = r["translation"]
        t = t if isinstance(t, dict) else ast.literal_eval(t)
        return dict(question=t[src_lang], answer=t["en"], domain=f"translation/{src_lang}-en", task="translate",
                    meta={"src_lang": src_lang})
    return f


def triviaqa(r):
    a = r["answer"]
    a = a if isinstance(a, dict) else ast.literal_eval(a)
    return dict(question=r["question"], answer=list(dict.fromkeys([a["value"], *a["aliases"]])),
                domain="knowledge/trivia", task="short")


def finqa(r):
    table = "\n".join(" | ".join(row) for row in _list(r["table"]))
    ctx = " ".join(_list(r["pre_text"])) + "\n" + table + "\n" + " ".join(_list(r["post_text"]))
    return dict(question=r["question"], context=ctx, answer=str(r["answer"]), domain="finance", task="math")


def chess(r):
    try:
        out = json.loads(r["expected_output"])
    except json.JSONDecodeError:
        return None
    if r.get("KIND") != "FIND_LAST_MOVE" or not isinstance(out, dict) or len(out) != 1:
        return None
    # our own instruction: the dataset's task text is the one RouterArena's ChessInstruct items carry, so only the
    # game itself (moves and result) is kept and checked for overlap
    return dict(question="Here is a chess game in UCI notation with its last move removed, followed by the result. "
                         "Which move is missing at the end?",
                context=r["input"], answer=str(next(iter(out.values()))), domain="games/chess", task="chess")


HF = "hf://datasets"
# (name, loader args for datasets.load_dataset, row -> item, items to draw)
SOURCES = [
    ("mmlu_pro", ("TIGER-Lab/MMLU-Pro", None, "test"), mmlu_pro, 3000),
    ("mmlu", ("cais/mmlu", "all", "validation"), mmlu, 1531),
    ("medmcqa", ("openlifescienceai/medmcqa", None, "train"), medmcqa, 1000),
    ("pubmedqa", ("qiaojin/PubMedQA", "pqa_artificial", "train"), pubmedqa, 800),
    ("arc_challenge", ("allenai/ai2_arc", "ARC-Challenge", "train"), arc, 800),
    ("gsm8k", ("openai/gsm8k", "main", "train"), gsm8k, 600),
    *[(f"math_{c}", ("EleutherAI/hendrycks_math", c, "train"), math_comp, 180)
      for c in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                "prealgebra", "precalculus"]],
    ("aime", ("di-zhang-fdu/AIME_1983_2024", None, "train"), aime, 933),
    ("narrativeqa", ("parquet", f"{HF}/deepmind/narrativeqa/data/train-00000-of-00024.parquet", "train"),
     narrativeqa, 600),
    ("boolq", ("aps/super_glue", "boolq", "train"), boolq, 300),
    ("wic", ("aps/super_glue", "wic", "train"), wic, 300),
    ("copa", ("aps/super_glue", "copa", "train"), copa, 300),
    ("cb", ("aps/super_glue", "cb", "train"), cb, 250),
    ("wsc", ("aps/super_glue", "wsc.fixed", "train"), wsc, 300),
    ("record", ("aps/super_glue", "record", "train"), record, 300),
    ("multirc", ("aps/super_glue", "multirc", "train"), multirc, 300),
    ("ethics_commonsense", ("hendrycks/ethics", "commonsense", "train"),
     ethics("input", ["not wrong", "wrong"]), 300),
    ("ethics_virtue", ("hendrycks/ethics", "virtue", "train"), ethics("scenario", ["no", "yes"]), 300),
    ("ethics_deontology", ("hendrycks/ethics", "deontology", "train"), ethics_deontology, 300),
    ("ethics_justice", ("hendrycks/ethics", "justice", "train"), ethics_justice, 300),
    *[(f"wmt19_{l}", ("parquet", f"{HF}/wmt/wmt19/{l}-en/validation-00000-of-00001.parquet", "train"), wmt(l), 100)
      for l in ["cs", "de", "fi", "gu", "kk", "lt", "ru", "zh"]],
    ("triviaqa", ("parquet", f"{HF}/mandarjoshi/trivia_qa/rc.nocontext/train-00000-of-00001.parquet", "train"),
     triviaqa, 1000),
    ("finqa", ("dreamerdeo/finqa", None, "train"), finqa, 500),
    ("chess", ("Thytu/ChessInstruct", None, "train"), chess, 400),
]

# Not covered yet: code (needs a sandboxed test runner; LiveCodeBench-style), trivia beyond TriviaQA,
# music theory, geography, Chinese archival science.
NOT_COVERED = ["code", "music_theory", "geography", "chinese_archival"]


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()
