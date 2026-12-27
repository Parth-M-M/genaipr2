"""Run live PR 2 experiments on the configured Gemini provider and save real results.

Executes:
- Task 1: Token study (tiktoken vs Gemini-reported input tokens across 5 text types)
- Task 4: JSON-mode reliability (20 runs each: prompt-only, OpenAI-compat json_object, native Gemini response_schema)
- Task 5: Pydantic retry loop (mock proof + 20 real get_structured calls)
- Task 6: 5-sentence English -> Hindi -> Gujarati -> back-translation pipeline -> updates data/translation_ratings.csv
          (NOTE: native_rating_1_to_5 is left blank for an actual human native speaker — never fabricated.)
- Task 9: Invoice Extractor on ALL 6 invoices -> field-level accuracy + math verification + human-review flags
- Task 10: Summarizes calls_log.csv metrics

Saves full JSON report to outputs/exports/experiment_results.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import tiktoken
from pydantic import ValidationError

from llm_client import (
    CALLS_LOG_PATH,
    RateLimitError,
    chat,
    chat_gemini_native_json,
    extract_json_text,
    get_structured,
    is_provider_configured,
)
from schemas import SentimentResult, TranslationPipelineResult
from vision_tools import evaluate_invoice_fields, extract_invoice, load_ground_truth

OUT_JSON = ROOT / "outputs" / "exports" / "experiment_results.json"


def retry_transient(fn, max_attempts=5):
    for i in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            if ("429" in msg or "503" in msg or isinstance(exc, RateLimitError)) and i < max_attempts:
                wait = min(30, 3 * i)
                print(f"  transient error ({msg[:60]}), sleeping {wait}s...")
                time.sleep(wait)
                continue
            raise


def score_raw_sentiment(raw_text: str) -> tuple[bool, bool]:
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


def main() -> None:
    if not is_provider_configured("gemini"):
        raise SystemExit("GEMINI_API_KEY is not configured in .env")

    report: dict = {"model": "gemini-3.5-flash-lite", "date": "2026-12-27"}

    # ------------------------------------------------------------------
    # Task 1: Token Study
    # ------------------------------------------------------------------
    print("[Task 1] Token study (tiktoken vs Gemini-reported usage)...")
    enc = tiktoken.get_encoding("cl100k_base")
    samples = {
        "English": "API keys must stay inside a local .env file and never be committed to GitHub.",
        "Hindi (Devanagari)": "एपीआई कुंजी को हमेशा लोकल .env फ़ाइल में रखें और कभी गिटहब पर अपलोड न करें।",
        "Gujarati": "API કીને હંમેશા લોકલ .env ફાઇલમાં રાખો અને ક્યારેય GitHub પર અપલોડ ન કરો.",
        "Python Code": "def add(a: int, b: int) -> int:\n    return a + b\nprint(add(3, 5))",
        "Emoji": "🚀🔥✅🤖📚💡🎯⚡🎉🧠📊🛠️",
    }
    token_rows = []
    for label, text in samples.items():
        tk = len(enc.encode(text))
        res = retry_transient(
            lambda t=text: chat("gemini", [{"role": "user", "content": t}], tool="exp_token_study")
        )
        token_rows.append(
            {
                "type": label,
                "characters": len(text),
                "tiktoken_tokens": tk,
                "chars_per_token": round(len(text) / tk, 2),
                "gemini_in_tokens": res.input_tokens,
            }
        )
        time.sleep(0.35)
    report["task1_tokens"] = token_rows
    print("  done:", [(r["type"], r["tiktoken_tokens"], r["gemini_in_tokens"]) for r in token_rows])

    # ------------------------------------------------------------------
    # Task 4: JSON-Mode Reliability (20 runs each)
    # ------------------------------------------------------------------
    print("[Task 4] JSON-mode reliability (20 runs × 3 modes)...")
    n_runs = 20
    prompt_t4 = (
        "Return JSON for sentiment of 'The demo worked smoothly, thanks!' "
        "with exact keys: label (positive|negative|neutral|mixed), confidence (0-1 float), reasons (list of strings)."
    )
    json_rows = []
    for mode in ["prompt_only", "openai_compat_json_object", "gemini_native_schema"]:
        parsed_ok, schema_ok = 0, 0
        latencies = []
        for idx in range(n_runs):
            if mode == "prompt_only":
                r = retry_transient(lambda: chat("gemini", [{"role": "user", "content": prompt_t4}], tool="exp_json_prompt"))
            elif mode == "openai_compat_json_object":
                r = retry_transient(
                    lambda: chat(
                        "gemini",
                        [{"role": "user", "content": prompt_t4}],
                        response_format={"type": "json_object"},
                        tool="exp_json_mode",
                    )
                )
            else:
                r = retry_transient(lambda: chat_gemini_native_json(prompt_t4, model_cls=SentimentResult))
            p_ok, s_ok = score_raw_sentiment(r.content)
            parsed_ok += int(p_ok)
            schema_ok += int(s_ok)
            latencies.append(r.latency_sec)
            time.sleep(0.3)
        row = {
            "mode": mode,
            "runs": n_runs,
            "parse_success_pct": round(parsed_ok / n_runs * 100, 1),
            "schema_valid_pct": round(schema_ok / n_runs * 100, 1),
            "avg_latency_sec": round(sum(latencies) / len(latencies), 3),
        }
        json_rows.append(row)
        print(" ", row)
    report["task4_json_reliability"] = json_rows

    # ------------------------------------------------------------------
    # Task 5: Pydantic Retry Loop (mock + 20 real calls)
    # ------------------------------------------------------------------
    print("[Task 5] Pydantic retry loop (mock + 20 real calls)...")
    mock_obj, mock_meta = get_structured(
        SentimentResult,
        [{"role": "user", "content": "Classify: Thank you so much!"}],
        max_retries=3,
        mock_outputs=[
            "{bad json",
            '{"label": "happy", "confidence": 1.8, "reasons": []}',
            '```json\n{"label": "positive", "confidence": 0.92, "reasons": ["expresses gratitude"]}\n```',
        ],
        log_enabled=False,
    )
    counts = {"attempt_1": 0, "attempt_2": 0, "attempt_3": 0, "fail": 0}
    test_msgs = [
        f"Project milestone #{i+1} compiled cleanly on the first try!" if i % 2 == 0
        else f"The Wi-Fi dropped again right before demo #{i+1}, super frustrating."
        for i in range(20)
    ]
    for msg in test_msgs:
        try:
            _, meta = retry_transient(
                lambda m=msg: get_structured(
                    SentimentResult,
                    [{"role": "user", "content": f"Classify sentiment of: '{m}'"}],
                    provider="gemini",
                    max_retries=3,
                    tool="exp_retry_bench",
                )
            )
            counts[f"attempt_{meta['attempts']}"] += 1
        except Exception as exc:
            print("  retry fail:", exc)
            counts["fail"] += 1
        time.sleep(0.3)
    report["task5_retries"] = {"mock_attempts": mock_meta["attempts"], "real_20_counts": counts}
    print("  done:", report["task5_retries"])

    # ------------------------------------------------------------------
    # Task 6: Translation en -> hi -> gu -> en back-translation
    # ------------------------------------------------------------------
    print("[Task 6] Running 5 en->hi->gu->en translations...")
    ratings_path = ROOT / "data" / "translation_ratings.csv"
    ratings_df = pd.read_csv(ratings_path)
    trans_records = []
    updated_rows = []
    for _, row in ratings_df.iterrows():
        src = str(row["source_text"])
        t_obj, _ = retry_transient(
            lambda s=src: get_structured(
                TranslationPipelineResult,
                [
                    {
                        "role": "user",
                        "content": (
                            f"Translate step-by-step in JSON:\n"
                            f"1. `source_text`: {s}\n"
                            f"2. `hindi_text`: Hindi (Devanagari)\n"
                            f"3. `gujarati_text`: Gujarati script translated from your Hindi\n"
                            f"4. `back_translation_en`: English translated back from your Gujarati\n"
                            f"5. `meaning_preserved_notes`: brief drift note"
                        ),
                    }
                ],
                provider="gemini",
                tool="exp_translation",
            )
        )
        trans_records.append(t_obj.model_dump())
        updated_rows.append(
            {
                "pair_id": int(row["pair_id"]),
                "direction": "en->hi->gu",
                "source_text": src,
                "translated_text": f"HI: {t_obj.hindi_text} | GU: {t_obj.gujarati_text}",
                "back_translation": t_obj.back_translation_en,
                "native_rating_1_to_5": "",
                "reviewer_notes": f"PENDING native speaker rating (AI back-translation note: {t_obj.meaning_preserved_notes})",
            }
        )
        time.sleep(0.35)
    pd.DataFrame(updated_rows).to_csv(ratings_path, index=False, encoding="utf-8")
    report["task6_translations"] = trans_records
    print("  updated data/translation_ratings.csv")

    # ------------------------------------------------------------------
    # Task 9: Invoice Extractor on ALL 6 invoices
    # ------------------------------------------------------------------
    print("[Task 9] Extracting all 6 invoices and scoring against ground_truth.json...")
    gt_map = load_ground_truth(ROOT / "data" / "invoices" / "ground_truth.json")
    inv_rows = []
    for fname in sorted(gt_map.keys()):
        img_path = ROOT / "data" / "invoices" / fname
        inv, audit, meta = retry_transient(
            lambda p=img_path: extract_invoice(p.read_bytes(), "image/png", "gemini")
        )
        scores = evaluate_invoice_fields(inv, gt_map[fname])
        inv_rows.append(
            {
                "filename": fname,
                "fields": scores,
                "accuracy_pct": round(sum(scores.values()) / len(scores) * 100, 1),
                "needs_human_review": audit["needs_human_review"],
                "review_reasons": audit["review_reasons"],
                "extracted_total": inv.total,
                "expected_total": gt_map[fname]["total"],
                "latency_sec": meta["latency_sec"],
            }
        )
        print(f"  {fname}: {inv_rows[-1]['accuracy_pct']}% | review={audit['needs_human_review']} | {audit['review_reasons']}")
        time.sleep(0.4)
    report["task9_invoices"] = inv_rows

    # ------------------------------------------------------------------
    # Task 10: Call Log Summary
    # ------------------------------------------------------------------
    df_log = pd.read_csv(CALLS_LOG_PATH)
    df_log["success_num"] = df_log["success"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    log_summary = []
    for prov, grp in df_log.groupby("provider", dropna=False):
        log_summary.append(
            {
                "provider": str(prov),
                "calls": int(len(grp)),
                "success_pct": round(float(grp["success_num"].mean()) * 100, 1),
                "avg_latency_sec": round(float(pd.to_numeric(grp["latency_sec"], errors="coerce").mean()), 3),
                "total_tokens": int(pd.to_numeric(grp["total_tokens"], errors="coerce").fillna(0).sum()),
                "est_total_cost_usd": round(float(pd.to_numeric(grp["estimated_cost_usd"], errors="coerce").fillna(0).sum()), 6),
            }
        )
    report["task10_log_summary"] = log_summary

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full experiment report to {OUT_JSON}")


if __name__ == "__main__":
    main()
