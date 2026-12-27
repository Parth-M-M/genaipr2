"""Pydantic v2 schemas and validators for GenAI PR 2: Multi-Provider AI Toolkit."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Task 4: Notes Transformation
# ---------------------------------------------------------------------------
class NotesTransformation(BaseModel):
    title: str = Field(..., min_length=3, max_length=120, description="Short clear title for the notes")
    summary: str = Field(..., min_length=10, max_length=600, description="Concise 1-3 sentence summary")
    action_items: list[str] = Field(
        ...,
        min_length=1,
        description="Concrete action items extracted from the messy notes",
    )

    @field_validator("action_items")
    @classmethod
    def clean_action_items(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items if item.strip()]
        if not cleaned:
            raise ValueError("action_items must contain at least one non-empty item")
        return cleaned


# ---------------------------------------------------------------------------
# Task 6: Sentiment & Translation
# ---------------------------------------------------------------------------
class SentimentResult(BaseModel):
    label: Literal["positive", "negative", "neutral", "mixed"]
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1")
    reasons: list[str] = Field(..., min_length=1, max_length=5, description="Brief clues from the text")

    @field_validator("reasons")
    @classmethod
    def non_empty_reasons(cls, items: list[str]) -> list[str]:
        cleaned = [r.strip() for r in items if r.strip()]
        if not cleaned:
            raise ValueError("reasons must include at least one explanation")
        return cleaned


class TranslationPipelineResult(BaseModel):
    source_text: str = Field(..., min_length=1)
    hindi_text: str = Field(..., min_length=1, description="English translated into Hindi (Devanagari)")
    gujarati_text: str = Field(..., min_length=1, description="Hindi translated into Gujarati script")
    back_translation_en: str = Field(..., min_length=1, description="Gujarati translated back to English")
    meaning_preserved_notes: str = Field(
        default="",
        description="Brief note on any drift or nuance change from source to back-translation",
    )


# ---------------------------------------------------------------------------
# Task 7: Project 1 (WhatsApp Reply Assistant), JSON Generator, Project 2 (Quiz Maker)
# ---------------------------------------------------------------------------
class ReplyOption(BaseModel):
    style_label: str = Field(..., min_length=2, max_length=50, description="e.g., Warm, Direct, Playful")
    reply_text: str = Field(..., min_length=2, max_length=600)


class WhatsAppReplyResponse(BaseModel):
    incoming_sentiment: SentimentResult
    language: Literal["English", "Hindi", "Gujarati", "Hinglish"]
    tone: str = Field(..., min_length=2, max_length=40)
    replies: list[ReplyOption] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Exactly 3 distinct reply options",
    )


class GeneratedDataset(BaseModel):
    dataset_name: str = Field(..., min_length=2, max_length=80)
    description: str = Field(..., min_length=5, max_length=300)
    rows: list[dict[str, Any]] = Field(..., min_length=1, max_length=50)

    @field_validator("rows")
    @classmethod
    def non_empty_rows(cls, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if any(not isinstance(r, dict) or not r for r in rows):
            raise ValueError("Each row in rows must be a non-empty JSON object")
        return rows


class QuizQuestion(BaseModel):
    question: str = Field(..., min_length=8, max_length=400)
    options: list[str] = Field(..., min_length=4, max_length=4, description="Exactly 4 answer choices")
    correct_index: int = Field(..., ge=0, le=3, description="0-based index of the correct option")
    explanation: str = Field(..., min_length=8, max_length=500)

    @field_validator("options")
    @classmethod
    def unique_non_empty_options(cls, opts: list[str]) -> list[str]:
        cleaned = [o.strip() for o in opts]
        if any(not o for o in cleaned):
            raise ValueError("Quiz options cannot be empty")
        if len(set(o.lower() for o in cleaned)) < 4:
            raise ValueError("All 4 quiz options must be distinct")
        return cleaned


class QuizSet(BaseModel):
    topic: str = Field(..., min_length=2, max_length=120)
    questions: list[QuizQuestion] = Field(..., min_length=1, max_length=15)


# ---------------------------------------------------------------------------
# Task 8: Story Image Creator (Chained Pipeline)
# ---------------------------------------------------------------------------
class StoryScene(BaseModel):
    scene_number: int = Field(..., ge=1, le=6)
    title: str = Field(..., min_length=2, max_length=80)
    narration: str = Field(..., min_length=15, max_length=500)
    visual_action: str = Field(..., min_length=10, max_length=300)
    setting: str = Field(..., min_length=3, max_length=150)


class StoryDraft(BaseModel):
    title: str = Field(..., min_length=3, max_length=100)
    style: str = Field(..., min_length=2, max_length=60)
    character_name: str = Field(..., min_length=2, max_length=50)
    character_description: str = Field(
        ...,
        min_length=20,
        max_length=400,
        description="Fixed visual anchor description reused verbatim in every image prompt",
    )
    scenes: list[StoryScene] = Field(..., min_length=3, max_length=4)


class SceneImagePrompt(BaseModel):
    scene_number: int = Field(..., ge=1, le=6)
    prompt: str = Field(..., min_length=25, max_length=800)


class StoryImagePrompts(BaseModel):
    character_anchor: str = Field(..., min_length=15, max_length=400)
    prompts: list[SceneImagePrompt] = Field(..., min_length=3, max_length=4)


# ---------------------------------------------------------------------------
# Task 9: Vision Tools & Project 3 (Invoice Extractor)
# ---------------------------------------------------------------------------
class ImageDescription(BaseModel):
    brief: str = Field(..., min_length=5, max_length=200, description="One-sentence summary")
    standard: str = Field(..., min_length=15, max_length=600, description="Paragraph-length description")
    detailed: str = Field(..., min_length=30, max_length=1500, description="Fine-grained visual breakdown")
    alt_text: str = Field(..., min_length=5, max_length=200, description="Concise accessible alt text")


class DocumentAnalysis(BaseModel):
    document_type: str = Field(..., min_length=2, max_length=80)
    key_facts: list[str] = Field(..., min_length=2, max_length=12)
    questions: list[str] = Field(..., min_length=3, max_length=3, description="Exactly 3 useful follow-up questions")


class InvoiceLineItem(BaseModel):
    description: str = Field(..., min_length=1, max_length=200)
    quantity: float = Field(..., gt=0)
    unit_price: float = Field(..., ge=0)
    amount: float = Field(..., ge=0)


class Invoice(BaseModel):
    vendor: str = Field(..., min_length=1, max_length=150)
    invoice_number: str = Field(..., min_length=1, max_length=80)
    date: str = Field(..., min_length=4, max_length=40, description="ISO YYYY-MM-DD preferred if present")
    currency: str = Field(..., min_length=1, max_length=10, description="e.g., USD, INR, EUR")
    line_items: list[InvoiceLineItem] = Field(..., min_length=1)
    subtotal: float = Field(..., ge=0)
    tax: float = Field(..., ge=0)
    total: float = Field(..., ge=0)

    def audit_math(self, tolerance: float = 0.01) -> dict[str, Any]:
        """Deterministically verify line sums and grand total without hiding printed discrepancies."""
        line_sum = round(sum(item.amount for item in self.line_items), 2)
        item_mismatches = []
        for idx, item in enumerate(self.line_items, start=1):
            expected_amt = round(item.quantity * item.unit_price, 2)
            if abs(expected_amt - item.amount) > tolerance:
                item_mismatches.append(
                    f"Line {idx} ('{item.description}'): {item.quantity} × {item.unit_price:.2f} = {expected_amt:.2f}, got {item.amount:.2f}"
                )

        lines_match_subtotal = abs(line_sum - self.subtotal) <= tolerance
        computed_total = round(self.subtotal + self.tax, 2)
        subtotal_plus_tax_match_total = abs(computed_total - self.total) <= tolerance

        reasons: list[str] = []
        reasons.extend(item_mismatches)
        if not lines_match_subtotal:
            reasons.append(f"Line items sum ({line_sum:.2f}) != subtotal ({self.subtotal:.2f})")
        if not subtotal_plus_tax_match_total:
            reasons.append(
                f"Subtotal + tax ({self.subtotal:.2f} + {self.tax:.2f} = {computed_total:.2f}) != total ({self.total:.2f})"
            )

        return {
            "line_sum": line_sum,
            "expected_total": computed_total,
            "lines_match_subtotal": lines_match_subtotal,
            "subtotal_plus_tax_match_total": subtotal_plus_tax_match_total,
            "item_mismatches": item_mismatches,
            "needs_human_review": len(reasons) > 0,
            "review_reasons": reasons,
        }


def schema_json_str(model_cls: type[BaseModel]) -> str:
    """Return a compact JSON Schema string suitable for embedding in prompts."""
    import json

    return json.dumps(model_cls.model_json_schema(), indent=2)
