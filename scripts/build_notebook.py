"""Build GenAI_PR2.ipynb (Tasks 1-6 experiments) cleanly as valid nbformat 4.5 JSON."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
    }


cells = [
    md(
        """# GenAI PR 2 — Tasks 1–6 Experiments Notebook

**Multi-Provider AI Toolkit**  
Date checked: **2026-12-27**

> **Notes:**
> - Keys are loaded only from `.env` (never hard-coded or printed).
> - Sections requiring Groq or OpenAI check `is_provider_configured(...)` and cleanly skip with `'not accessible / not configured'` if that key is absent.
> - Use **Restart & Run All** after placing your `GEMINI_API_KEY` (and optional `GROQ_API_KEY`) in `.env`."""
    ),
    code(
        """import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tiktoken
from dotenv import load_dotenv
from pydantic import ValidationError

from llm_client import (
    PROVIDERS,
    chat,
    chat_gemini_native_json,
    extract_json_text,
    get_default_model,
    get_structured,
    is_provider_configured,
)
from schemas import (
    NotesTransformation,
    SentimentResult,
    TranslationPipelineResult,
)

load_dotenv()

for p in PROVIDERS:
    status = "CONFIGURED" if is_provider_configured(p) else "not configured / not accessible"
    print(f"{p:8s} -> {status} (default model: {get_default_model(p)})")"""
    ),
    md(
        """## Task 1 — Token Study (`tiktoken` vs Provider-Reported Usage)

Compare characters per token across 5 scripts/types: **English, Hindi, Gujarati, Python code, and Emoji**.  
Why do Hindi and Gujarati cost more tokens? Most general-purpose BPE tokenizers were trained heavily on English web text, so Devanagari and Gujarati Unicode characters split into smaller sub-word or byte-level tokens (fewer characters per token → higher token count → higher latency & cost)."""
    ),
    code(
        """enc = tiktoken.get_encoding("cl100k_base")

samples = {
    "English": "API keys must stay inside a local .env file and never be committed to GitHub.",
    "Hindi": "एपीआई कुंजी को हमेशा लोकल .env फ़ाइल में रखें और कभी गिटहब पर अपलोड न करें।",
    "Gujarati": "API કીને હંમેશા લોકલ .env ફાઇલમાં રાખો અને ક્યારેય GitHub પર અપલોડ ન કરો.",
    "Code": "def add(a: int, b: int) -> int:\\n    return a + b\\nprint(add(3, 5))",
    "Emoji": "🚀🔥✅🤖📚💡🎯⚡🎉🧠📊🛠️",
}

rows = []
for label, text in samples.items():
    toks = len(enc.encode(text))
    provider_in_toks = None
    if is_provider_configured("gemini"):
        try:
            res = chat("gemini", [{"role": "user", "content": f"Repeat the word OK only. Ignore: {text}"}], tool="nb_token_study")
            provider_in_toks = res.input_tokens
        except Exception as exc:
            provider_in_toks = f"err: {exc}"
    rows.append({
        "Type": label,
        "Characters": len(text),
        "tiktoken_tokens": toks,
        "Chars_per_token": round(len(text) / toks, 2),
        "Gemini_reported_in_tokens": provider_in_toks,
    })

df_tokens = pd.DataFrame(rows)
df_tokens"""
    ),
    code(
        """ax = df_tokens.plot(x="Type", y="Chars_per_token", kind="bar", legend=False, figsize=(7, 3.8), color="#2563eb")
ax.set_ylabel("Characters per token (higher = cheaper)")
ax.set_title("tiktoken (cl100k_base): Characters per Token by Text Type")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()"""
    ),
    md(
        """## Task 2 — Stateless Multi-Turn Chat, History Trimming, Tokens vs Turns & Latency

LLM chat APIs are **stateless**: unless we resend previous `user` and `assistant` messages, the model forgets everything from earlier turns. Below we simulate a growing conversation, trim history to the last `N=2` turns, plot token growth, measure **TTFT vs total streaming time**, and benchmark 5 prompts."""
    ),
    code(
        """from terminal_chat import trim_history

if is_provider_configured("gemini"):
    sys_msg = {"role": "system", "content": "Reply in one short sentence."}
    history = [sys_msg]
    prompts = [
        "Hi, my fictional name is Aarav and I love robotics.",
        "I am studying Python APIs this week.",
        "What is a token in one line?",
        "What is my fictional name and hobby?",
    ]
    turn_tokens_full = []
    turn_tokens_trim = []
    for idx, p in enumerate(prompts, start=1):
        history.append({"role": "user", "content": p})
        trimmed = trim_history(history, max_turns=2)
        est_full = len(enc.encode(json.dumps(history)))
        est_trim = len(enc.encode(json.dumps(trimmed)))
        turn_tokens_full.append(est_full)
        turn_tokens_trim.append(est_trim)
        res = chat("gemini", history, tool="nb_multiturn")
        history.append({"role": "assistant", "content": res.content})
        print(f"Turn {idx}: {res.content}")

    # Demonstrate stateless call without history
    stateless_res = chat("gemini", [{"role": "user", "content": "What is my fictional name?"}], tool="nb_stateless")
    print("\\n[Stateless check - no history sent]:", stateless_res.content)

    plt.figure(figsize=(6.5, 3.5))
    plt.plot(range(1, len(prompts) + 1), turn_tokens_full, marker="o", label="Full history")
    plt.plot(range(1, len(prompts) + 1), turn_tokens_trim, marker="s", label="Trimmed (last N=2 turns)")
    plt.xlabel("Turn")
    plt.ylabel("Estimated Prompt Tokens")
    plt.title("Tokens vs Conversation Turns")
    plt.legend()
    plt.tight_layout()
    plt.show()
else:
    print("Gemini not configured — add GEMINI_API_KEY in .env to run Task 2 live.")"""
    ),
    code(
        """# Streaming TTFT vs total time & 5-prompt latency check across configured providers
latency_prompts = [
    "Name 2 benefits of JSON.",
    "Give 1 tip to protect API keys.",
    "What does HTTP 429 mean?",
    "Define multimodal AI in 12 words.",
    "Why use Pydantic with LLMs?",
]

latency_rows = []
for prov in ["gemini", "groq", "openai"]:
    if not is_provider_configured(prov):
        print(f"{prov}: not accessible / key not configured")
        continue
    times = []
    for p in latency_prompts:
        r = chat(prov, [{"role": "user", "content": p}], tool="nb_latency")
        times.append(r.latency_sec)
    latency_rows.append({"provider": prov, "avg_latency_sec": round(sum(times) / len(times), 3), "min_s": round(min(times), 3), "max_s": round(max(times), 3)})

    # Streaming TTFT test on one prompt
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    for chunk in chat(prov, [{"role": "user", "content": "Explain streaming LLM responses in 2 short sentences."}], stream=True, tool="nb_stream"):
        if ttft is None:
            ttft = time.perf_counter() - t0
        chunks.append(chunk)
    total_t = time.perf_counter() - t0
    print(f"{prov} streaming -> TTFT: {ttft:.3f}s | Total: {total_t:.3f}s")

pd.DataFrame(latency_rows)"""
    ),
    md(
        """## Task 3 — Provider Comparison & Monthly Cost Calculation

Compute the monthly cost of **1,000 WhatsApp replies/day** (30,000 replies/month, **300 input + 150 output tokens** per reply = **9.0M input, 4.5M output**)."""
    ),
    code(
        """from llm_client import MODEL_PRICING_USD_PER_1M

replies_per_month = 1000 * 30
in_m = (replies_per_month * 300) / 1_000_000
out_m = (replies_per_month * 150) / 1_000_000

cost_rows = []
for model_name, (in_price, out_price) in MODEL_PRICING_USD_PER_1M.items():
    cost_rows.append({
        "Model": model_name,
        "In_$/1M": in_price,
        "Out_$/1M": out_price,
        "Monthly_In_$": round(in_m * in_price, 2),
        "Monthly_Out_$": round(out_m * out_price, 2),
        "Total_Monthly_$": round(in_m * in_price + out_m * out_price, 2),
    })

pd.DataFrame(cost_rows).sort_values("Total_Monthly_$")"""
    ),
    md(
        """## Task 4 — Structured Output Reliability (Prompt-only vs JSON Mode vs Native Schema)

Change `N_RUNS = 20` for your final measured benchmark (defaults to `5` here so quick tests finish fast under free-tier RPM caps). Also transforms `data/sample_messy_notes.txt` into `NotesTransformation` JSON."""
    ),
    code(
        """N_RUNS = 5  # Set to 20 for the full PR 2 experiment run
test_prompt = (
    "Return JSON for sentiment of 'The demo worked smoothly, thanks!' "
    "with exact keys: label (positive|negative|neutral|mixed), confidence (0-1 float), reasons (list of strings)."
)

def score_raw(raw_text: str) -> tuple[bool, bool]:
    cleaned = extract_json_text(raw_text)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return False, False
    try:
        SentimentResult.model_validate(obj)
        return True, True
    except ValidationError:
        return True, False

bench_rows = []
if is_provider_configured("gemini"):
    for mode in ["prompt_only", "openai_compat_json_object", "gemini_native_schema"]:
        parsed_ok, schema_ok = 0, 0
        for _ in range(N_RUNS):
            if mode == "prompt_only":
                r = chat("gemini", [{"role": "user", "content": test_prompt}], tool="nb_json_bench")
            elif mode == "openai_compat_json_object":
                r = chat("gemini", [{"role": "user", "content": test_prompt}], response_format={"type": "json_object"}, tool="nb_json_bench")
            else:
                r = chat_gemini_native_json(test_prompt, model_cls=SentimentResult)
            p_ok, s_ok = score_raw(r.content)
            parsed_ok += int(p_ok)
            schema_ok += int(s_ok)
        bench_rows.append({
            "Mode": mode,
            "Runs": N_RUNS,
            "Parse_Success_%": round(parsed_ok / N_RUNS * 100, 1),
            "Schema_Valid_%": round(schema_ok / N_RUNS * 100, 1),
        })

    # Transform messy notes
    messy_notes = Path("data/sample_messy_notes.txt").read_text(encoding="utf-8")
    notes_obj, notes_meta = get_structured(
        NotesTransformation,
        [{"role": "user", "content": f"Transform these messy notes into clean JSON:\\n{messy_notes}"}],
        provider="gemini",
        tool="nb_notes_transform",
    )
    print("Transformed Messy Notes JSON:")
    print(notes_obj.model_dump_json(indent=2))
else:
    print("Gemini not configured — skipping live Task 4 calls.")

pd.DataFrame(bench_rows)"""
    ),
    md(
        """## Task 5 — Pydantic Validation & Self-Correcting Retry Loop

First, prove `get_structured(..., max_retries=3)` works deterministically with **forced bad outputs** (mocked). Then run real calls (set `N_REAL = 20` for final submission)."""
    ),
    code(
        """# 1. Deterministic mock proof (no API cost)
mock_sequence = [
    "Sure! Here is your JSON: {bad_json",  # Attempt 1: malformed JSON
    '{"label": "happy", "confidence": 1.8, "reasons": []}',  # Attempt 2: invalid enum, range > 1, empty list
    '```json\\n{"label": "positive", "confidence": 0.92, "reasons": ["expresses gratitude"]}\\n```',  # Attempt 3: valid!
]

validated_mock, mock_meta = get_structured(
    SentimentResult,
    [{"role": "user", "content": "Classify: Thank you so much!"}],
    max_retries=3,
    mock_outputs=mock_sequence,
    log_enabled=False,
)
print("Mock succeeded on attempt:", mock_meta["attempts"])
print("Validated object:", validated_mock.model_dump())
pd.DataFrame(mock_meta["attempt_history"])"""
    ),
    code(
        """# 2. Real API retry statistics
N_REAL = 5  # Set to 20 for final submission
counts = {"attempt_1": 0, "attempt_2": 0, "attempt_3": 0, "fail": 0}

if is_provider_configured("gemini"):
    for i in range(N_REAL):
        try:
            _, meta = get_structured(
                SentimentResult,
                [{"role": "user", "content": f"Classify sentiment of: 'Project build #{i+1} finally passed on the first try!'"}],
                provider="gemini",
                max_retries=3,
                tool="nb_retry_bench",
            )
            counts[f"attempt_{meta['attempts']}"] += 1
        except Exception:
            counts["fail"] += 1
    print(f"Real calls ({N_REAL}):", counts)
else:
    print("Gemini not configured — mock proof succeeded above.")"""
    ),
    md(
        """## Task 6 — Multi-Variable Prompt Template, 6 Tones, Sentiment on 10 Messages & Translation Pipeline

- Uses a **6-variable prompt template** (`message`, `sender`, `relationship`, `tone`, `language`, `length`).
- Runs the same message across **6 tones**.
- Runs `SentimentResult` on all **10 made-up messages** in `data/sample_chats.json` (including Hinglish).
- Translates **English → Hindi → Gujarati → back to English** for 5 sentences so a native speaker can record 1–5 ratings in `data/translation_ratings.csv`."""
    ),
    code(
        """TEMPLATE = (
    "Write a single WhatsApp reply.\\n"
    "Sender: {sender}\\n"
    "Relationship: {relationship}\\n"
    "Incoming message: {message}\\n"
    "Tone: {tone}\\n"
    "Language: {language}\\n"
    "Length: {length}\\n"
    "Output only the reply text."
)

tones = ["friendly", "professional", "polite", "empathetic", "humorous", "assertive"]
if is_provider_configured("gemini"):
    base_kwargs = dict(
        sender="Rohan",
        relationship="college friend",
        message="Bhai kal class miss ho gayi, Python notes bhej dega kya?",
        language="Hinglish",
        length="1-2 lines",
    )
    for t in tones:
        r = chat("gemini", [{"role": "user", "content": TEMPLATE.format(tone=t, **base_kwargs)}], tool="nb_tone")
        print(f"[{t.upper():12s}] {r.content.strip()}")
else:
    print("Gemini not configured — add GEMINI_API_KEY in .env to run tones live.")"""
    ),
    code(
        """chats = json.loads(Path("data/sample_chats.json").read_text(encoding="utf-8"))
sent_rows = []
if is_provider_configured("gemini"):
    for c in chats:
        s_obj, _ = get_structured(
            SentimentResult,
            [{"role": "user", "content": f"Classify the sentiment of this message ({c['language']}): {c['message']}"}],
            provider="gemini",
            tool="nb_sentiment_10",
        )
        sent_rows.append({
            "id": c["id"],
            "language": c["language"],
            "label": s_obj.label,
            "confidence": s_obj.confidence,
            "message": c["message"],
        })
pd.DataFrame(sent_rows)"""
    ),
    code(
        """# English -> Hindi -> Gujarati -> Back-translation (English)
ratings_df = pd.read_csv("data/translation_ratings.csv")
trans_rows = []
if is_provider_configured("gemini"):
    for _, row in ratings_df.iterrows():
        src = row["source_text"]
        t_obj, _ = get_structured(
            TranslationPipelineResult,
            [{"role": "user", "content": (
                f"Translate step-by-step in JSON:\\n"
                f"1. `source_text`: {src}\\n"
                f"2. `hindi_text`: Hindi (Devanagari)\\n"
                f"3. `gujarati_text`: Gujarati script translated from your Hindi\\n"
                f"4. `back_translation_en`: English translated back from your Gujarati\\n"
                f"5. `meaning_preserved_notes`: brief drift note"
            )}],
            provider="gemini",
            tool="nb_translation",
        )
        trans_rows.append(t_obj.model_dump())
    df_trans = pd.DataFrame(trans_rows)
    display(df_trans)
else:
    print("Gemini not configured — open data/translation_ratings.csv to record native-speaker ratings after running.")"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = ROOT / "GenAI_PR2.ipynb"
out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {out_path} ({len(cells)} cells)")
