"""Grounding check: every figure in an answer must be traceable to tool output (or to the question itself).

This does not prove an answer is right, only that its numbers were not invented. A figure is grounded if it matches a number in some
tool result to the precision the answer states it (so 12.3 matches 12.34), including percentages (0.42 -> 42%). Dates, ordinals and the
integers 0-10 are ignored (they are counts and list numbering, and a check that rejects "top 3" would be unusable): that is a stated limit.
"""
import re

NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{4}-\d{2}\b")


def _decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def numbers_in(text):
    text = DATE.sub(" ", text)
    out = []
    for m in NUM.finditer(text):
        raw = m.group(0)
        pct = raw.endswith("%")
        raw = raw.rstrip("%").replace(",", "")
        try:
            out.append((float(raw), _decimals(raw), pct, m.group(0)))
        except ValueError:
            continue
    return out


def flatten(obj, acc=None):
    """Every number in a JSON-like structure, including numbers written inside strings."""
    acc = [] if acc is None else acc
    if isinstance(obj, bool):
        return acc
    if isinstance(obj, (int, float)):
        acc.append(float(obj))
    elif isinstance(obj, str):
        acc.extend(v for v, *_ in numbers_in(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            flatten(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            flatten(v, acc)
    return acc


def _match(val, dec, pct, pool):
    """val equals some pooled number to the precision it was written with (a percentage may equal the pooled fraction x 100)."""
    tol = 0.5 * 10 ** -dec + 1e-9
    return any(abs(val - p) <= tol or (pct and abs(val - p * 100.0) <= tol) for p in pool)


def check(answer, tool_results, question=""):
    """-> {'grounded': bool, 'ungrounded': [str], 'checked': int}"""
    pool = flatten(tool_results) + [v for v, *_ in numbers_in(question)]
    bad, checked = [], 0
    for val, dec, pct, raw in numbers_in(answer):
        if dec == 0 and not pct and 0 <= val <= 10:
            continue
        checked += 1
        if not _match(val, dec, pct, pool):
            bad.append(raw)
    return {"grounded": not bad, "ungrounded": bad, "checked": checked}
