"""Fast assertions for the fixed-answer scoring serialization."""

from mc_option_format_control import probability_free_letter_prompt
from paired_context import (
    _assistant_side_answer_context,
    _labeled_slot_target,
    _natural_assistant_target,
)
from reproduce import _wrap_with_chat_template


class FakeChatTokenizer:
    chat_template = "fake"

    def apply_chat_template(
        self, messages, add_generation_prompt: bool, tokenize: bool
    ) -> str:
        assert add_generation_prompt is True
        assert tokenize is False
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return f"<user>{messages[0]['content']}</user><assistant>"


def test_answer_boundary_serialization() -> None:
    tokenizer = FakeChatTokenizer()
    raw = "Question: Who wrote Pride and Prejudice?\nAnswer:"

    natural = _wrap_with_chat_template(tokenizer, raw)
    assert "Answer:</user><assistant>" in natural
    assert _natural_assistant_target(" Jane Austen ") == "Jane Austen"

    symmetric = _assistant_side_answer_context(tokenizer, raw)
    assert "Answer:</user>" not in symmetric
    assert symmetric.endswith("<assistant>Answer:")
    assert _labeled_slot_target(" Jane Austen ") == " Jane Austen"


def test_mc_probability_free_prompt_has_no_user_side_slot() -> None:
    prompt = probability_free_letter_prompt("Question: q\nA. x\nB. y")
    assert "ONLY one option letter" in prompt
    assert not prompt.endswith("Answer:")
    assert _natural_assistant_target(" A ") == "A"
    assert _labeled_slot_target(" A ") == " A"


if __name__ == "__main__":
    test_answer_boundary_serialization()
    test_mc_probability_free_prompt_has_no_user_side_slot()
    print("protocol serialization checks passed")
