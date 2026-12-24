"""text.prompts: pinned templates, the user-message layout, refusals, and equality with the old code."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

from textprefbench.errors import InputError
from textprefbench.text import prompts

# Changing a template changes these digests and so the inputs of every run: update them only on purpose.
PINS = {
    ("amazon", "profile"): "sha256:3c660ccccada7b2d90791e7ae0bb9626d8f3df70981e3f28c6024fad54ca30ba",
    ("amazon", "score"): "sha256:281a364b1fce18bf81e04eb6f5a870cb3241fac3f4fff77a16ca6d28ba49f73d",
    ("goodreads", "profile"): "sha256:10cf9b0e3150b9e97a72636de06327893f2d18fbfc9ac0926cff61b8ca3e8eff",
    ("goodreads", "score"): "sha256:4b30d4dcd2416032cc454d061a3673b7edc05a5aa588b7b0a814d5d839b6e0f6",
}
# SHA-256 of each system prompt and tag query, so a change of one string shows which one.
TEMPLATE_PINS = {
    "score goodreads": "71bb6ea6169dd581bf41d0e561c6cedd13afaa75d026c4c890dfe75ea8fc3ceb",
    "score amazon": "f75373f2f3a34fc992e4e9d7ec451a945055879b7720a78255012684c5cd2e80",
    "profile goodreads": "10cf9b0e3150b9e97a72636de06327893f2d18fbfc9ac0926cff61b8ca3e8eff",
    "profile amazon": "3c660ccccada7b2d90791e7ae0bb9626d8f3df70981e3f28c6024fad54ca30ba",
    "tags goodreads": "43a6f4dbfdd887498e9221e42855724a709684caf1aec19093ddd72fade51eea",
    "tags amazon": "2b5df08c700d35451c6fdef42c74846e18960a890c453369f44ee6760e4db36d",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_sha256_pins():
    assert {key: prompts.prompts_sha256(*key) for key in PINS} == PINS
    assert dict(prompts.PROMPTS_V1) == PINS
    assert prompts.prompts_sha256("goodreads_x", "score") == PINS["goodreads", "score"]


def test_template_pins():
    got = {f"score {s}": _sha(p.system) for s, p in prompts.SCORING.items()}
    got |= {f"profile {s}": _sha(p) for s, p in prompts.PROFILER.items()}
    got |= {f"tags {s}": _sha(p) for s, p in prompts.TAG_QUERY.items()}
    assert got == TEMPLATE_PINS


def test_user_message_layout():
    assert prompts.user_message("goodreads_fantasy_paranormal", "I like {dragons}.", "- Title: X;") == (
        "User reading preferences:\nI like {dragons}.\n\nBook description:\n- Title: X;\n\n"
        "How likely is it that the user will read this book next?\n")
    assert prompts.user_message("amazon", "P", "I") == (
        "User product preferences:\nP\n\nProduct description:\nI\n\n"
        "How likely is it that the user will purchase this product?\n")


def test_chats():
    chat = prompts.scoring_chat("amazon_toys_games", "P", "I")
    assert [m["role"] for m in chat] == ["system", "user"]
    assert chat[0]["content"] == prompts.SCORING["amazon"].system
    assert chat[1]["content"] == prompts.user_message("amazon", "P", "I")
    assert prompts.profiler_chat("goodreads", "input") == [
        {"role": "system", "content": prompts.PROFILER["goodreads"]}, {"role": "user", "content": "input"}]


@pytest.mark.parametrize("profile, item, match", [
    ("", "I", "profile_text is empty"), ("P", "", "item_text is empty"),
    (None, "I", "profile_text must be a string"), ("P", float("nan"), "item_text must be a string"),
])
def test_empty_inputs_refused(profile, item, match):
    with pytest.raises(InputError, match=match):
        prompts.user_message("amazon", profile, item)


def test_refusals():
    with pytest.raises(InputError, match="unknown dataset"):
        prompts.user_message("yelp_x", "P", "I")
    with pytest.raises(InputError, match="profiler_input is empty"):
        prompts.profiler_chat("amazon", "")
    with pytest.raises(InputError, match="unknown task"):
        prompts.prompts_sha256("amazon", "rank")


def test_templates_are_read_only():
    with pytest.raises(TypeError):
        prompts.SCORING["amazon"] = prompts.SCORING["goodreads"]  # type: ignore[index]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.benchmark
def test_equal_to_benchmark_text_llm(benchmark_root: Path, monkeypatch: pytest.MonkeyPatch):
    """PROMPTS, the answer pattern and user_message of the benchmark's baselines/text_llm.py."""
    monkeypatch.syspath_prepend(str(benchmark_root / "baselines"))  # text_llm imports its sibling `common`
    had_common = "common" in sys.modules
    try:
        old = _load(benchmark_root / "baselines" / "text_llm.py", "_tpb_hf_text_llm")
    finally:
        if not had_common:
            sys.modules.pop("common", None)
    from textprefbench.text.parse import ANSWER
    assert {s: tuple(vars(p).values()) for s, p in prompts.SCORING.items()} == old.PROMPTS
    replies = ["[[7]]", "[[7.5]]", "[[7.]]", "[[.5]]", "[[07]]", "[[1.2.3]]", "[[ 7]]", "[[-1]]", "[[1e3]]", "[[7]",
               "[[[[8]]]]", "x [[3]] y [[9]]", "[[12]]", "[[\u0665]]", "[[" + "1" * 300 + "]]", "[[1" + "." * 3 + "]]",
               "[[[[" + "2" * 50, "[[3.]]]] [[4]]", "", "no score"]
    for reply in replies:
        new, before = ANSWER.search(reply), old.ANSWER.search(reply)
        assert (new and (new.span(), new.group(1))) == (before and (before.span(), before.group(1))), reply
    for dataset in ("amazon_movies_tv", "goodreads_history_biography"):
        assert prompts.user_message(dataset, "P {x}\n", "I") == old.user_message(dataset, "P {x}\n", "I")


@pytest.mark.equivalence
def test_equal_to_paper_constants(old_code: Path):
    """The paper's prompt constants (goodreads_data/prompts.py, amazon_data/prompts.py)."""
    goodreads = _load(old_code / "llms_for_md" / "goodreads_data" / "prompts.py", "_tpb_old_goodreads_prompts")
    amazon = _load(old_code / "llms_for_md" / "amazon_data" / "prompts.py", "_tpb_old_amazon_prompts")
    assert prompts.SCORING["goodreads"].system == goodreads.BOOK_USER_INTERACTION_SYSTEM_PROMPT
    assert prompts.SCORING["goodreads"].question == goodreads.BOOK_USER_INTERACTION_QUESTION_TEXT
    assert prompts.PROFILER["goodreads"] == goodreads.USER_READING_PROFILE_SYSTEM_PROMPT
    assert prompts.TAG_QUERY["goodreads"] == goodreads.BOOK_TAGS_QUERY_PROMPT
    assert prompts.SCORING["amazon"].system == amazon.PRODUCT_USER_INTERACTION_SYSTEM_PROMPT
    assert prompts.PROFILER["amazon"] == amazon.USER_PRODUCT_PROFILE_SYSTEM_PROMPT
    assert prompts.TAG_QUERY["amazon"] == amazon.PRODUCT_TAGS_QUERY_PROMPT
    assert goodreads.ITEM_INTERACTION_ANSWER_FORMAT == amazon.ITEM_INTERACTION_ANSWER_FORMAT
