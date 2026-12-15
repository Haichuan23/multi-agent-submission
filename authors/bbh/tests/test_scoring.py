from __future__ import annotations

import sys
from pathlib import Path

BBH_DIR = Path(__file__).resolve().parent.parent
if str(BBH_DIR) not in sys.path:
    sys.path.insert(0, str(BBH_DIR))

from dataset import load_task_frame  # noqa: E402
from tasks import extract_answer, is_multiple_choice, score_answer  # noqa: E402

DATA_DIR = BBH_DIR / "data"


def test_is_multiple_choice() -> None:
    assert is_multiple_choice("(B)")
    assert is_multiple_choice("(A)")
    assert not is_multiple_choice("False")
    assert not is_multiple_choice("11")
    assert not is_multiple_choice("(AB)")


def test_extract_answer_markers() -> None:
    assert extract_answer("Reasoning here.\nSo the answer is (B).") == "(B)"
    assert extract_answer("blah. The answer is B") == "B"
    assert extract_answer("stuff\nAnswer: False") == "False"
    # Last match wins.
    assert extract_answer("the answer is A\nSo the answer is (C).") == "(C)"
    # Strip markdown / quotes.
    assert extract_answer('So the answer is **valid**.') == "valid"
    # Fallback to last non-empty line.
    assert extract_answer("first\n\n11") == "11"


def test_score_multiple_choice() -> None:
    assert score_answer("Justification...\nSo the answer is (B).", "(B)") == 1.0
    assert score_answer("So the answer is (A).", "(B)") == 0.0
    # Extraction when prediction says 'the answer is B'.
    assert score_answer("The answer is B", "(B)") == 1.0
    assert score_answer("The answer is B", "(C)") == 0.0


def test_score_free_form() -> None:
    assert score_answer("So the answer is False.", "False") == 1.0
    # Case / space insensitive.
    assert score_answer("so the answer is   false  ", "False") == 1.0
    assert score_answer("So the answer is Yes.", "Yes") == 1.0
    assert score_answer("So the answer is 11.", "11") == 1.0
    assert score_answer("So the answer is valid.", "valid") == 1.0
    assert score_answer("So the answer is invalid.", "valid") == 0.0
    assert score_answer("So the answer is True.", "False") == 0.0


def test_real_rows() -> None:
    if not (DATA_DIR / "boolean_expressions.parquet").exists():
        print("SKIP test_real_rows: raw BBH parquet files are not included in the submission bundle.")
        return

    # boolean_expressions: free-form True/False
    bf = load_task_frame("boolean_expressions", DATA_DIR)
    row = bf.iloc[0]
    target = str(row["target"])
    assert not is_multiple_choice(target)
    correct = f"Working it out.\nSo the answer is {target}."
    wrong_val = "True" if target.lower() == "false" else "False"
    wrong = f"Working it out.\nSo the answer is {wrong_val}."
    assert score_answer(correct, target) == 1.0
    assert score_answer(wrong, target) == 0.0

    # date_understanding: multiple choice (X)
    du = load_task_frame("date_understanding", DATA_DIR)
    row = du.iloc[0]
    target = str(row["target"])  # e.g. '(B)'
    assert is_multiple_choice(target)
    letter = target.strip("()")
    other = "A" if letter != "A" else "C"
    assert score_answer(f"Reasoning.\nSo the answer is {target}.", target) == 1.0
    assert score_answer(f"Reasoning.\nSo the answer is ({other}).", target) == 0.0

    # word_sorting: free-form sorted list
    ws = load_task_frame("word_sorting", DATA_DIR)
    row = ws.iloc[0]
    target = str(row["target"])
    assert not is_multiple_choice(target)
    assert score_answer(f"Sorted.\nSo the answer is {target}.", target) == 1.0
    assert score_answer("Sorted.\nSo the answer is zzz qqq.", target) == 0.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("ALL TESTS PASSED")
