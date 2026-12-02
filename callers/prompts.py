"""Our own prompt formats, one per task. They ask for a short working and a final answer line we can parse.

These are written for this project; none is derived from RouterArena's templates or eval configs.
"""

from sources import LETTERS

FINAL = {
    "mcq": "Think briefly, then give your final answer on the last line as 'Answer: <letter>'.",
    "label": "Think briefly, then give your final answer on the last line as 'Answer: <one of: {labels}>'.",
    "math": "Work it out, then put only the final answer in \\boxed{{}} on the last line.",
    "short": "Reply with a short answer (a few words). Put it on the last line as 'Answer: <answer>'.",
    "translate": "Translate the text into English. Reply with the translation only.",
    "chess": "Reply on the last line as 'Answer: <move in UCI notation, e.g. e2e4>'.",
    "code_stdin": "Write a Python 3 program that reads the input from standard input and prints the answer to standard "
                  "output. End your reply with the complete program in one ```python code block.",
    "code_functional": "Complete the starter code below in Python 3, keeping the class and method signature. End your "
                       "reply with the complete solution in one ```python code block.",
}


# sources whose rows carry no question of their own
ASK = {
    "ethics_commonsense": "By ordinary moral standards, is what the narrator did clearly wrong, or not wrong?",
    "ethics_virtue": "Does the person in this scenario show the trait named above?",
}


def render(item: dict) -> str:
    parts = []
    if item.get("context"):
        parts.append(item["context"])
    parts.append(item["question"])
    if item["source"] in ASK:
        parts.append(ASK[item["source"]])
    if item["task"] == "mcq":
        parts.append("\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item["options"])))
    if item["task"] == "code":
        final = FINAL["code_" + item["kind"]]
        if item.get("starter_code"):
            final += "\n\n```python\n" + item["starter_code"].rstrip() + "\n```"
        parts.append(final)
        return "\n\n".join(parts)
    final = FINAL[item["task"]]
    if item["task"] == "label":
        final = final.format(labels=", ".join(item["labels"]))
    elif item["task"] == "math":
        final = final.format()
    parts.append(final)
    return "\n\n".join(parts)
