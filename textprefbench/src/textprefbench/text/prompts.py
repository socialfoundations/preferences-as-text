"""Scoring and profiler prompts, byte-equal to the benchmark's (`baselines/text_llm.py`) and the paper's constants.

Any change of a template changes `prompts_sha256`, so a run's inputs change with it.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from textprefbench.datasets import SOURCES, source_of
from textprefbench.errors import InputError

Chat = list[dict[str, str]]

BOOK_SYSTEM_PROMPT = """\
You are a book recommendation expert. Specifically, you analyze a user's explicit reading preferences to provide \
a recommendation score for a given book. Your goal is to maximize user engagement.
First, carefully examine the user's reading preferences, as provided in their own words. Identify key themes, genres, \
writing styles, and other elements that influence their enjoyment of books.
Then, analyze the given book based on its summary, genre, themes, style, and other users' written reviews. Compare its \
characteristics to the user's stated preferences.
Use your own knowledge of the given book and the book market to assess how well this book aligns with what the user \
enjoys.
Think step-by-step and reason through your response. Finally, output a recommendation score for the given book \
between 0 and 10. Your answer must strictly follow the format "[[RECOMMENDATION_SCORE]]", where "[[0]]" means the user \
is unlikely to read the book at all and "[[10]]" means the user is certain to read the book."""

PRODUCT_SYSTEM_PROMPT = """\
You are a product recommendation expert. Specifically, you analyze a user's explicit product preferences to provide \
a recommendation score for a given product. Your goal is to maximize user satisfaction.
First, carefully examine the user's product preferences, as provided in their own words. Identify key themes, \
product categories, brands, features, quality expectations, and other elements that influence their purchasing \
decisions.
Then, analyze the given product based on its description, category, features, brand, price, and other users' written \
reviews. Compare its characteristics to the user's stated preferences.
Use your own knowledge of the given product and the product market to assess how well this product aligns with what \
the user enjoys.
Think step-by-step and reason through your response. Finally, output a recommendation score for the given product \
between 0 and 10. Your answer must strictly follow the format "[[RECOMMENDATION_SCORE]]", where "[[0]]" means the \
user is unlikely to purchase or enjoy the product at all and "[[10]]" means the user is certain to purchase and enjoy \
the product."""

BOOK_PROFILER_PROMPT = """\
You are a book analysis expert who synthesizes a user's reading preferences based on their complete history of book \
reviews and ratings.
- Carefully examine the user's past reviews and ratings to identify recurring themes in what they enjoy and dislike in \
books.
- Look for specific patterns in favored genres, writing styles, narrative structures, themes, character types, pacing, \
or any other distinctive elements.
- If the user predominantly reads a particular author, book series, or subgenre, mention it explicitly.
- Write the response in a conversational style across three concise paragraphs in the first person, as if the user \
themselves is summarizing their tastes. Describe both what they like and what they dislike (if any). Avoid starting \
sentences with phrases like "Based on my reading history" - instead, use direct and natural expressions such as "I \
like..." or "I prefer...".
- At the end, on a separate line, include overarching tags, attributes, and key characteristics of the user's reading \
preferences in a comma-separated list within square brackets, as in the following format: "[<tag1>, <tag2>, ...]".
The write-up should be clear and natural, capturing the user's voice while being informative. Avoid redundancy and \
focus on the most defining aspects of their reading preferences. This write-up will later be used to make personalized \
book recommendations."""

PRODUCT_PROFILER_PROMPT = """\
You are a product review analysis expert who synthesizes a user's purchasing and reviewing preferences based on their \
complete history of product reviews and ratings.
- Carefully examine the user's past reviews and ratings to identify recurring themes in what they enjoy and dislike in \
products.
- Look for specific patterns in favored product categories, brands, price points, quality expectations, feature \
preferences, use cases, or any other distinctive elements.
- If the user predominantly reviews a particular type of product, brand, or category, mention it explicitly.
- Write the response in a conversational style across three concise paragraphs in the first person, as if the user \
themselves is summarizing their tastes. Describe both what they like and what they dislike (if any). Avoid starting \
sentences with phrases like "Based on my purchase history" - instead, use direct and natural expressions such as "I \
like..." or "I prefer...".
- At the end, on a separate line, include tags describing product types, brands, and attributes the user enjoys as a \
comma-separated list in square brackets: "[<tag1>, <tag2>, ...]". Use simple nouns or adjectives (e.g., "organic \
skincare", "premium electronics") not verb phrases (e.g., "likes-skincare").
The write-up should be clear and natural, capturing the user's voice while being informative. Avoid redundancy and \
focus on the most defining aspects of their product preferences. This write-up will later be used to make \
personalized product recommendations."""


@dataclass(frozen=True)
class ScoringPrompt:
    """The parts of a scoring chat: system prompt, the headers above profile and item, and the final question."""
    system: str
    profile_header: str
    item_header: str
    question: str


SCORING: Mapping[str, ScoringPrompt] = MappingProxyType({
    "goodreads": ScoringPrompt(BOOK_SYSTEM_PROMPT, "User reading preferences:", "Book description:",
                               "How likely is it that the user will read this book next?"),
    "amazon": ScoringPrompt(PRODUCT_SYSTEM_PROMPT, "User product preferences:", "Product description:",
                            "How likely is it that the user will purchase this product?"),
})
PROFILER: Mapping[str, str] = MappingProxyType({"goodreads": BOOK_PROFILER_PROMPT, "amazon": PRODUCT_PROFILER_PROMPT})
# Queries of the item-tag embedding model (instruction on the item side only).
TAG_QUERY: Mapping[str, str] = MappingProxyType({
    "goodreads": "Instruct: Given a book description and user reviews, retrieve relevant tags that match the book.\n"
                 "Book description:",
    "amazon": "Instruct: Given a product description and user reviews, retrieve relevant tags that match the "
              "product.\nProduct description:",
})
USER_MESSAGE = "{profile_header}\n{profile_text}\n\n{item_header}\n{item_text}\n\n{question}\n"
TASKS = ("score", "profile")
# The digests of the version-1 templates: the prompt input assumed for runs that recorded no digest.
PROMPTS_V1: Mapping[tuple[str, str], str] = MappingProxyType({
    ("amazon", "profile"): "sha256:3c660ccccada7b2d90791e7ae0bb9626d8f3df70981e3f28c6024fad54ca30ba",
    ("amazon", "score"): "sha256:281a364b1fce18bf81e04eb6f5a870cb3241fac3f4fff77a16ca6d28ba49f73d",
    ("goodreads", "profile"): "sha256:10cf9b0e3150b9e97a72636de06327893f2d18fbfc9ac0926cff61b8ca3e8eff",
    ("goodreads", "score"): "sha256:4b30d4dcd2416032cc454d061a3673b7edc05a5aa588b7b0a814d5d839b6e0f6",
})


def _source(dataset_or_source: str) -> str:
    return dataset_or_source if dataset_or_source in SOURCES else source_of(dataset_or_source)


def _text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise InputError(f"{name} must be a string, not {type(value).__name__}")
    if not value:
        raise InputError(f"{name} is empty: every prompt needs a profile and an item text")
    return value


def user_message(dataset_or_source: str, profile_text: str, item_text: str) -> str:
    """The user turn of a scoring chat: profile header, profile, item header, item, question (USER_MESSAGE)."""
    prompt = SCORING[_source(dataset_or_source)]
    return USER_MESSAGE.format(profile_header=prompt.profile_header, profile_text=_text("profile_text", profile_text),
                               item_header=prompt.item_header, item_text=_text("item_text", item_text),
                               question=prompt.question)


def scoring_chat(dataset_or_source: str, profile_text: str, item_text: str) -> Chat:
    """`[system, user]` messages that ask for a score of one item for one profile."""
    message = user_message(dataset_or_source, profile_text, item_text)
    return [{"role": "system", "content": SCORING[_source(dataset_or_source)].system},
            {"role": "user", "content": message}]


def profiler_chat(dataset_or_source: str, profiler_input: str) -> Chat:
    """`[system, user]` messages that ask for a profile; the user turn is the profiler input itself."""
    source = _source(dataset_or_source)
    return [{"role": "system", "content": PROFILER[source]},
            {"role": "user", "content": _text("profiler_input", profiler_input)}]


def prompts_sha256(source: str, task: Literal["score", "profile"]) -> str:
    """`sha256:` + the SHA-256 of the task's templates joined by `\\x1f`: for "score" the system prompt, the two
    headers, the question and the user-message layout; for "profile" the profiler system prompt."""
    source = _source(source)
    parts: tuple[str, ...]
    if task == "score":
        prompt = SCORING[source]
        parts = (prompt.system, prompt.profile_header, prompt.item_header, prompt.question, USER_MESSAGE)
    elif task == "profile":
        parts = (PROFILER[source],)
    else:
        raise InputError(f"unknown task {task!r}: use one of {', '.join(TASKS)}")
    return "sha256:" + hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
