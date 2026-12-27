"""Task 9: Vision AI helpers & Project 3 Invoice Extractor + accuracy evaluation."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any

import pandas as pd

from llm_client import (
    ChatResult,
    build_vision_messages,
    chat,
    get_default_model,
    get_structured,
)
from schemas import DocumentAnalysis, ImageDescription, Invoice


def guess_mime_type(filename: str) -> str:
    mime, _ = mimetypes.guess_type(filename)
    if mime and mime.startswith("image/"):
        return mime
    return "image/png"


def describe_image(
    image_bytes: bytes,
    mime_type: str = "image/png",
    provider: str = "gemini",
    model: str | None = None,
    api_key_override: str | None = None,
) -> tuple[ImageDescription, dict[str, Any]]:
    chosen_model = model or get_default_model(provider, vision=True)
    prompt = (
        "Analyze this image and return JSON with 3 description detail levels (`brief`, `standard`, `detailed`) "
        "plus concise accessible `alt_text`."
    )
    messages = build_vision_messages(prompt, [(image_bytes, mime_type)], provider=provider)
    return get_structured(
        ImageDescription,
        messages,
        provider=provider,
        model=chosen_model,
        tool="image_describer",
        api_key_override=api_key_override,
    )


def analyze_document(
    image_bytes: bytes,
    mime_type: str = "image/png",
    provider: str = "gemini",
    model: str | None = None,
    api_key_override: str | None = None,
) -> tuple[DocumentAnalysis, dict[str, Any]]:
    chosen_model = model or get_default_model(provider, vision=True)
    prompt = (
        "Read this document photo (ticket, menu, marksheet, receipt, etc.) and return JSON with "
        "`document_type`, a list of concrete `key_facts`, and exactly 3 useful follow-up `questions`."
    )
    messages = build_vision_messages(prompt, [(image_bytes, mime_type)], provider=provider)
    return get_structured(
        DocumentAnalysis,
        messages,
        provider=provider,
        model=chosen_model,
        tool="document_analyzer",
        api_key_override=api_key_override,
    )


def compare_two_images(
    img1: tuple[bytes, str],
    img2: tuple[bytes, str],
    provider: str = "gemini",
    model: str | None = None,
    question: str = "Compare these two images clearly: similarities, key differences, layout/text differences, and main takeaway.",
    api_key_override: str | None = None,
) -> ChatResult:
    chosen_model = model or get_default_model(provider, vision=True)
    messages = build_vision_messages(question, [img1, img2], provider=provider)
    res = chat(
        provider=provider,
        messages=messages,
        model=chosen_model,
        tool="image_comparison",
        temperature=0.2,
        api_key_override=api_key_override,
    )
    assert isinstance(res, ChatResult)
    return res


def extract_invoice(
    image_bytes: bytes,
    mime_type: str = "image/png",
    provider: str = "gemini",
    model: str | None = None,
    api_key_override: str | None = None,
) -> tuple[Invoice, dict[str, Any], dict[str, Any]]:
    """Extract structured Invoice JSON and run deterministic arithmetic audit."""
    chosen_model = model or get_default_model(provider, vision=True)
    prompt = (
        "Extract every field from this invoice image EXACTLY as printed into valid JSON.\n"
        "IMPORTANT: Do NOT silently 'fix' arithmetic mistakes on the printed invoice—extract the exact printed "
        "line items, subtotal, tax, and total so downstream math verification can flag discrepancies.\n"
        "Use ISO date format YYYY-MM-DD when possible and standard 3-letter currency codes (USD, INR, EUR)."
    )
    messages = build_vision_messages(prompt, [(image_bytes, mime_type)], provider=provider)
    invoice, meta = get_structured(
        Invoice,
        messages,
        provider=provider,
        model=chosen_model,
        tool="invoice_extractor",
        max_retries=3,
        api_key_override=api_key_override,
    )
    audit = invoice.audit_math(tolerance=0.01)
    return invoice, audit, meta


def _norm_str(val: Any) -> str:
    return " ".join(str(val or "").strip().lower().split())


def evaluate_invoice_fields(extracted: Invoice, ground_truth: dict[str, Any], tolerance: float = 0.01) -> dict[str, bool]:
    """Compare extracted Invoice fields against hand-typed ground truth."""
    def num_match(a: float, b: float) -> bool:
        return abs(float(a) - float(b)) <= tolerance

    line_count_match = len(extracted.line_items) == len(ground_truth.get("line_items", []))
    return {
        "vendor": _norm_str(extracted.vendor) == _norm_str(ground_truth.get("vendor")),
        "invoice_number": _norm_str(extracted.invoice_number) == _norm_str(ground_truth.get("invoice_number")),
        "date": _norm_str(extracted.date) == _norm_str(ground_truth.get("date")),
        "currency": _norm_str(extracted.currency) == _norm_str(ground_truth.get("currency")),
        "line_item_count": line_count_match,
        "subtotal": num_match(extracted.subtotal, ground_truth.get("subtotal", -1)),
        "tax": num_match(extracted.tax, ground_truth.get("tax", -1)),
        "total": num_match(extracted.total, ground_truth.get("total", -1)),
    }


def load_ground_truth(gt_path: Path) -> dict[str, dict[str, Any]]:
    if not gt_path.exists():
        return {}
    rows = json.loads(gt_path.read_text(encoding="utf-8"))
    return {r["filename"]: r for r in rows}


def invoice_results_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    flat_rows = []
    for rec in records:
        inv: Invoice = rec["invoice"]
        audit: dict[str, Any] = rec["audit"]
        flat_rows.append(
            {
                "filename": rec.get("filename", ""),
                "vendor": inv.vendor,
                "invoice_number": inv.invoice_number,
                "date": inv.date,
                "currency": inv.currency,
                "num_items": len(inv.line_items),
                "line_sum": audit["line_sum"],
                "subtotal": inv.subtotal,
                "tax": inv.tax,
                "total": inv.total,
                "lines_match_subtotal": audit["lines_match_subtotal"],
                "subtotal_plus_tax_match_total": audit["subtotal_plus_tax_match_total"],
                "needs_human_review": audit["needs_human_review"],
                "review_reasons": "; ".join(audit["review_reasons"]),
            }
        )
    return pd.DataFrame(flat_rows)
