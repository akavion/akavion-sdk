"""Allowlisted reward functions, keyed by the plan's `dataset.reward` id.

`gsm8k_final_answer`: 1.0 when the completion's last `#### <number>` line
equals the GSM8K reference answer exactly (as a rational), else 0.0. This is
the adapter's own parser. It is not the frozen outcome-efficiency study
parser (workload.py), so rewards from the two are not interchangeable.
"""
from fractions import Fraction
import re

NUMBER = re.compile(r'-?\d+(?:\.\d+)?(?:/\d+)?')


def parse_number(text):
    text = text.strip().replace(',', '')
    if NUMBER.fullmatch(text) is None:
        return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def final_answer(text):
    """The value on the last line that starts with `####`, or None."""
    lines = [line.strip() for line in text.splitlines()]
    marked = [line for line in lines if line.startswith('####')]
    return parse_number(marked[-1][4:]) if marked else None


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    # Conversational completions: a list of messages; the assistant turn is the content.
    return ''.join(m.get('content') or '' for m in completion if isinstance(m, dict))


def gsm8k_final_answer(completions, answer, **_):
    rewards = []
    for completion, reference in zip(completions, answer, strict=True):
        expected = final_answer(reference)
        observed = final_answer(completion_text(completion))
        rewards.append(1.0 if expected is not None and observed == expected else 0.0)
    return rewards


REWARDS = {'gsm8k_final_answer': gsm8k_final_answer}
