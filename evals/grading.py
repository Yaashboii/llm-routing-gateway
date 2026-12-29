"""Automatic grading. No model judges another model's answer."""

import re
import string


def normalize(text: str) -> str:
    text = text.lower().translate(str.maketrans({c: " " for c in string.punctuation + "‘’´`–—"}))
    return " ".join(w for w in text.split() if w not in {"a", "an", "the"})


def grade(dataset: str, text: str, gold: list[str]) -> bool:
    if dataset in ("arc", "mmlu"):
        found = re.search(r"\b([A-J])\b", text)
        return bool(found) and found.group(1) == gold[0]
    if dataset == "gsm8k":
        after = re.findall(r"answer:\**\s*(.*)", text, flags=re.IGNORECASE)
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", after[-1]) if after else []
        numbers = numbers or re.findall(r"-?\d[\d,]*\.?\d*", text)[-1:]
        return bool(numbers) and float(numbers[0].replace(",", "")) == float(gold[0])
    # TriviaQA: an accepted answer must appear as whole words in the reply.
    reply = f" {normalize(text)} "
    return any(f" {normalize(g)} " in reply for g in gold if normalize(g))
