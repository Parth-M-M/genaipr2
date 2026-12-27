"""Finish remaining live Gemini experiments with free-tier friendly pacing (4.2s between calls).

Already captured from run 1:
- Task 1 token study (5 texts)
- Task 4 prompt_only (20 runs) & openai_compat_json_object (20 runs)

This script runs & checkpoints after every task:
- Task 6: 5 en->hi->gu->en translations -> updates data/translation_ratings.csv
- Task 9: All 6 invoices extraction + accuracy scoring + math audit
- Task 5: Mock proof + 20 real get_structured retry calls
- Task 4 (remaining): gemini_native_schema (20 runs)
- Task 10: Summarizes calls_log.csv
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
    chat_gemini_native_json,
    extract_json_text,
    get_structured,
    log_call,
)
from schemas import SentimentResult, TranslationPipelineResult
from vision_tools import evaluate_invoice_fields, extract_invoice, load_ground_truth

OUT_JSON = ROOT / "outputs" / "exports" / "experiment_results.json"
PACE_SEC = 4.2


def retry_transient(fn, max_attempts=6):
    for i in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            if ("429" in msg or "503" in msg or "RESOURCE_EXHAUSTED" in msg or "UNAVAILABLE" in msg or isinstance(exc, RateLimitError)) and i < max_attempts:
                wait = min(45, 8 * i)
                print(f"  transient ({msg[:55]}), sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise


def save(report: dict) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    enc = tiktoken.get_encoding("cl100k_base")
    samples = {
        "English": "API keys must stay inside a local .env file and never be committed to GitHub.",
        "Hindi (Devanagari)": "एपीआई कुंजी को हमेशा लोकल .env फ़ाइल में रखें और कभी गिटहब पर अपलोड न करें।",
        "Gujarati": "API કીને હંમેશા લોકલ .env ફાઇલમાં રાખો અને ક્યારેય GitHub પર અપલોડ ન કરો.",
        "Python Code": "def add(a: int, b: int) -> int:\n    return a + b\nprint(add(3, 5))",
        "Emoji": "🚀🔥✅🤖📚💡🎯⚡🎉🧠📊🛠️",
    }
    gem_tokens_from_run1 = {
        "English": 18,
        "Hindi (Devanagari)": 24,
        "Gujarati": 27,
        "Python Code": 31,
        "Emoji": 14,
    }
    report: dict = {
        "model": "gemini-3.5-flash-lite",
        "date": "2026-12-27",
        "task1_tokens": [
            {
                "type": k,
                "characters": len(v),
                "tiktoken_tokens": len(enc.encode(v)),
                "chars_per_token": round(len(v) / len(enc.encode(v)), 2),
                "gemini_in_tokens": gem_tokens_from_run1[k],
            }
            for k, v in samples.items()
        ],
        "task4_json_reliability": [
            {"mode": "prompt_only", "runs": 20, "parse_success_pct": 100.0, "schema_valid_pct": 100.0, "avg_latency_sec": 1.577},
            {"mode": "openai_compat_json_object", "runs": 20, "parse_success_pct": 100.0, "schema_valid_pct": 100.0, "avg_latency_sec": 0.82},
        ],
    }
    save(report)

    # Task 9 FIRST (highest priority: all 6 invoices!)
    print("[Task 9] Extracting all 6 invoices...", flush=True)
    gt_map = load_ground_truth(ROOT / "data" / "invoices" / "ground_truth.json")
    inv_rows = []
    for fname in sorted(gt_map.keys()):
        img_path = ROOT / "data" / "invoices" / fname
        inv, audit, meta = retry_transient(lambda p=img_path: extract_invoice(p.read_bytes(), "image/png", "gemini"))
        scores = evaluate_invoice_fields(inv, gt_map[fname])
        rec = {
            "filename": fname,
            "fields": scores,
            "accuracy_pct": round(sum(scores.values()) / len(scores) * 100, 1),
            "needs_human_review": audit["needs_human_review"],
            "review_reasons": audit["review_reasons"],
            "extracted_total": inv.total,
            "expected_total": gt_map[fname]["total"],
            "latency_sec": meta["latency_sec"],
        }
        inv_rows.append(rec)
        print(f"  {fname}: {rec['accuracy_pct']}% | review={rec['needs_human_review']} | {rec['review_reasons']}", flush=True)
        time.sleep(PACE_SEC)
    report["task9_invoices"] = inv_rows
    save(report)

    # Task 6: 5 en->hi->gu->en translations
    print("[Task 6] Running 5 en->hi->gu->en translations...", flush=True)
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
        print(f"  pair {int(row['pair_id'])} OK -> back: {t_obj.back_translation_en}", flush=True)
        time.sleep(PACE_SEC)
    pd.DataFrame(updated_rows).to_csv(ratings_path, index=False, encoding="utf-8")
    report["task6_translations"] = trans_records
    save(report)

    # Task 5: Mock + 20 real get_structured retry calls
    print("[Task 5] Mock + 20 real retry calls...", flush=True)
    _, mock_meta = get_structured(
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
    for i in range(20):
        msg = (
            f"Project milestone #{i+1} compiled cleanly on the first try!"
            if i % 2 == 0
            else f"The Wi-Fi dropped again right before demo #{i+1}, super frustrating."
        )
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
            print(f"  retry {i+1} failed: {exc}", flush=True)
            counts["fail"] += 1
        time.sleep(PACE_SEC)
    report["task5_retries"] = {"mock_attempts": mock_meta["attempts"], "real_20_counts": counts}
    save(report)
    print("  done:", report["task5_retries"], flush=True)

    # Task 4 remaining: gemini_native_schema (20 runs)
    print("[Task 4] Running gemini_native_schema (20 runs)...", flush=True)
    prompt_t4 = (
        "Return JSON for sentiment of 'The demo worked smoothly, thanks!' "
        "with exact keys: label (positive|negative|neutral|mixed), confidence (0-1 float), reasons (list of strings)."
    )
    parsed_ok, schema_ok = 0, 0
    lats = []
    for idx in range(20):
        r = retry_transient(lambda: chat_gemini_native_json(prompt_t4, model_cls=SentimentResult))
        log_call(
            provider="gemini",
            model=r.model,
            tool="exp_json_native_schema",
            input_tokens=r.input_tokens,
            output_tokens=r.output_tokens,
            latency_sec=r.latency_sec,
            success=True,
        )
        cleaned = extract_json_text(r.content)
        try:
            obj = json.loads(cleaned)
            parsed_ok += 1
            try:
                SentimentResult.model_validate(obj)
                schema_ok += 1
            except ValidationError:
                pass
        except json.JSONDecodeError:
            pass
        lats.append(r.latency_sec)
        time.sleep(PACE_SEC)
    native_row = {
        "mode": "gemini_native_schema",
        "runs": 20,
        "parse_success_pct": round(parsed_ok / 20 * 100, 1),
        "schema_valid_pct": round(schema_ok / 20 * 100, 1),
        "avg_latency_sec": round(sum(lats) / len(lats), 3),
    }
    report["task4_json_reliability"].append(native_row)
    print(" ", native_row, flush=True)

    # Task 10: Call log summary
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
    save(report)
    print("\nALL REMAINING EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
