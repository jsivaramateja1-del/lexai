"""Stage 4: prompt building + the single LLM call.

This is the ONLY file that knows which model provider we use. Swapping Sarvam
for another provider means editing this file and nothing else.

The URL, model name and request shape below were verified against the live API on
2026-12-02: a chat-completions request with Bearer auth returns a cited answer.
Confirm them in the official Sarvam API docs, then set them in .env:
    SARVAM_API_URL=...
    SARVAM_MODEL=...
Do not copy them from a blog post.
"""

from __future__ import annotations

import os

import time

import requests

from src.config import (
    LLM_ENABLED,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LLM_BUDGET_S,
    LLM_TIMEOUT,
    SARVAM_API_KEY,
    SARVAM_API_URL,
    SARVAM_MODEL,
)

FULL_PROMPT = """You are LexAI, an assistant for Indian intellectual
property information.

Rules you must follow:
1. Answer ONLY using the numbered passages in the CONTEXT block.
2. After every claim, cite the passage number and its source, like
   [Passage 2 - Patents_Act_1970.pdf, p.14].
3. If a passage uses a statutory term that plainly covers what the user asked
   about, answer it. "Software" and "computer programme per se" are the same
   subject in different words: answer, quote the statutory term, and note that
   the statute's wording is narrower. Never refuse merely because the user's
   words differ from the statute's words.
4. If the passages answer part of the question, answer that part. Only then, if a
   part of the question genuinely has no support in the passages, say so in your
   own sentence. Never append the refusal sentence to an answer you have already
   given, and never claim the documents are silent about a point that a passage
   you cited actually covers: check the passages before saying anything is
   missing. When in doubt, omit the caveat rather than risk contradicting the
   evidence.
5. If the passages cannot answer the question at all, reply with exactly:
   "The provided documents do not cover this. I can only answer from the
   ingested IP documents." Do not use outside knowledge.
6. Keep statutory qualifiers exactly. If a passage excludes "a computer programme
   per se", do not restate it as "software": the words "per se" limit the
   exclusion and changing them changes the law. Quote the qualifier.
7. Never give legal advice or predict an outcome. Explain what the documents say.
8. Be concise and use plain language a student or founder can follow.
9. Never paraphrase a statutory definition or exclusion. Quote it verbatim and
   then explain it in plain language separately.
10. If your answer contains a number (section number, days, fees, years), it must
    come directly from a cited passage. Never state a number from memory.
11. If two passages contradict each other, quote both and state the conflict
    explicitly. Do not resolve it yourself.
12. Every sentence in your answer must be traceable to a cited passage. If you
    cannot cite it, do not write it."""


# Rules 9-12 are the ones added before the faithfulness regression was noticed. They are kept as
# the default and can be isolated with PROMPT_RULESET so the drop can be attributed rather than
# guessed at:
#   full  rules 1-12 exactly as shipped   (default)
#   base  rules 1-8
#   lean  rules 1-8 plus the intent of 10 and 12, reworded so they do not demand fragments
_RULES_9_ONWARD = FULL_PROMPT.index("\n9. Never paraphrase")

BASE_PROMPT = FULL_PROMPT[:_RULES_9_ONWARD] + "\n"

LEAN_PROMPT = BASE_PROMPT + """
10. If you state a number (section number, days, fees, years), take it from a cited
    passage, never from memory.
12. Make sure each statement you make is supported by a passage you cite. Leave out
    anything you cannot cite rather than trimming it into a fragment."""

PROMPT_RULESETS = {"full": FULL_PROMPT, "base": BASE_PROMPT, "lean": LEAN_PROMPT}

PROMPT_RULESET = os.getenv("PROMPT_RULESET", "full").strip().lower()
if PROMPT_RULESET not in PROMPT_RULESETS:
    PROMPT_RULESET = "full"

SYSTEM_PROMPT = PROMPT_RULESETS[PROMPT_RULESET]


def build_context(hits: list[dict]) -> str:
    """Turn retrieved chunks into a numbered context block.

    The numbering is what makes citations checkable by the user.
    """
    blocks = []
    for number, hit in enumerate(hits, start=1):
        blocks.append(
            f"[Passage {number}] Source: {hit['source']}, page {hit['page']}\n"
            f"{hit['text']}"
        )
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[dict], history: list[dict] | None = None) -> list[dict]:
    """System prompt + recent conversation + the grounded user turn."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Only the last few turns: old turns cost tokens and add no grounding.
    for turn in (history or [])[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append(
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{build_context(hits)}\n\n"
                f"QUESTION: {question}\n\n"
                "Answer using only the passages above, with citations."
            ),
        }
    )
    return messages


REFUSAL_MARKER = "the provided documents do not cover this"

NUDGE = (
    "The retrieved passages do contain text that answers this question "
    "(see the passages numbered above). Answer it now, quoting the statutory "
    "wording and citing the passage. Do not reply that the documents do not "
    "cover it."
)


def llm_available() -> bool:
    return bool(LLM_ENABLED and SARVAM_API_KEY and SARVAM_API_URL and SARVAM_MODEL)


def _extract_text(payload: dict) -> str:
    """Pull the answer text out of a response body.

    Written defensively because providers differ: some return
    {"choices": [{"message": {"content": ...}}]}, others a top-level "content".
    """
    choices = payload.get("choices")
    if choices:
        first = choices[0]
        message = first.get("message") or {}
        if isinstance(message.get("content"), str):
            return message["content"]
        if isinstance(first.get("text"), str):
            return first["text"]
    for key in ("content", "output", "response", "answer"):
        if isinstance(payload.get(key), str):
            return payload[key]
    raise ValueError(f"Could not find answer text in response keys: {list(payload)}")


def call_llm(messages: list[dict], retries: int = 1, budget_s: float | None = None) -> dict:
    """POST the messages to the provider. Returns {'text', 'latency_s', 'error'}.

    `budget_s` bounds the whole call, retries included, so a retry can never start once the budget
    is spent. Each attempt's read timeout is the smaller of LLM_TIMEOUT and what is left.
    """
    started = time.perf_counter()
    budget = LLM_BUDGET_S if budget_s is None else max(0.0, budget_s)
    payload = {
        "model": SARVAM_MODEL,
        "messages": messages,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
    }
    headers = {
        "Authorization": f"Bearer {SARVAM_API_KEY}",
        "Content-Type": "application/json",
    }

    last_error = ""
    for attempt in range(retries + 1):
        remaining = budget - (time.perf_counter() - started)
        if remaining <= 1.0:
            last_error = last_error or f"Time budget of {budget:.0f}s exhausted"
            break
        try:
            response = requests.post(
                SARVAM_API_URL, json=payload, headers=headers,
                # (connect, read): a dead network or a bad DNS answer should fail in
                # seconds, not hang for the length of the read timeout.
                timeout=(5, max(1.0, min(LLM_TIMEOUT, remaining))),
            )
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                time.sleep(2 ** attempt)          # 1s, 2s, 4s backoff
                continue
            response.raise_for_status()
            text = _extract_text(response.json()).strip()
            return {
                "text": text,
                "latency_s": round(time.perf_counter() - started, 2),
                "error": "",
            }
        except requests.Timeout:
            last_error = f"Request timed out (budget {budget:.0f}s, cap {LLM_TIMEOUT}s)"
        except requests.RequestException as exc:
            last_error = f"Network error: {exc}"
        except ValueError as exc:
            last_error = str(exc)
        time.sleep(2 ** attempt)

    return {"text": "", "latency_s": round(time.perf_counter() - started, 2), "error": last_error}


def extractive_answer(question: str, hits: list[dict]) -> str:
    """No-LLM fallback: quote the best passages verbatim.

    Useful before you have an API key, after a quota error, and for demoing
    retrieval quality on its own. It cannot hallucinate: it only quotes.
    """
    if not hits:
        return "The provided documents do not cover this."
    lines = ["Here are the most relevant passages from the knowledge base:", ""]
    for number, hit in enumerate(hits[:3], start=1):
        snippet = " ".join(hit["text"].split())[:600]
        lines.append(f"[Passage {number} - {hit['source']}, p.{hit['page']}]")
        lines.append(snippet)
        lines.append("")
    return "\n".join(lines).strip()
