"""Where bank_instruct.py puts the instruction: tokenizer-free checks on the message edit."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bank_instruct import with_instruction  # noqa: E402

USER = {"role": "user", "content": "TASK: pick.\nCONSTRAINT: Only outcomes within the next 1 year matter.\nFORMAT: I choose: <a) or b)>"}


def test_user_place_adds_a_line_before_format_and_keeps_everything_else():
    msgs = [USER]
    got = with_instruction(msgs, "Think long-term.", "user")
    assert got[-1]["content"] == ("TASK: pick.\nCONSTRAINT: Only outcomes within the next 1 year matter.\n"
                                  "Think long-term.\nFORMAT: I choose: <a) or b)>")
    assert msgs == [USER]                                            # the input is not changed


def test_system_place_adds_or_extends_a_system_message():
    got = with_instruction([USER], "Think long-term.", "system")
    assert got == [{"role": "system", "content": "Think long-term."}, USER]
    sys_msg = {"role": "system", "content": "You are a financial assistant."}
    got = with_instruction([sys_msg, USER], "Think long-term.", "system")
    assert got[0]["content"] == "You are a financial assistant. Think long-term."
    assert got[1:] == [USER] and sys_msg["content"] == "You are a financial assistant."
