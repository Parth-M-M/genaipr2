"""Task 10: Integrated Multi-Provider AI Toolkit (Streamlit App).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from llm_client import (
    CALLS_LOG_PATH,
    PROVIDERS,
    ROOT_DIR,
    AuthError,
    LLMClientError,
    ProviderConfigError,
    RateLimitError,
    StructuredOutputError,
    get_default_model,
    get_structured,
    is_cloudflare_configured,
    is_provider_configured,
    stream_chat_with_stats,
)
from schemas import GeneratedDataset, QuizSet, WhatsAppReplyResponse
from story_chain import list_saved_checkpoints, run_story_chain
from vision_tools import (
    analyze_document,
    compare_two_images,
    describe_image,
    evaluate_invoice_fields,
    extract_invoice,
    guess_mime_type,
    invoice_results_to_dataframe,
    load_ground_truth,
)

st.set_page_config(
    page_title="Multi-Provider AI Toolkit (PR 2)",
    page_icon="🤖",
    layout="wide",
)

DATA_DIR = ROOT_DIR / "data"
INVOICE_DIR = DATA_DIR / "invoices"
SAMPLE_CHATS_PATH = DATA_DIR / "sample_chats.json"
SAMPLE_NOTES_PATH = DATA_DIR / "sample_notes.txt"
GROUND_TRUTH_PATH = INVOICE_DIR / "ground_truth.json"


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------
def show_metrics(meta: dict[str, Any]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tokens (In / Out)", f"{meta.get('input_tokens', 0)} / {meta.get('output_tokens', 0)}")
    c2.metric("Latency", f"{meta.get('latency_sec', 0.0):.2f} s")
    cost = meta.get("estimated_cost_usd", 0.0)
    c3.metric("Est. Paid Cost", f"${cost:.6f}")
    retries = meta.get("retries", 0)
    c4.metric("Retries", str(retries))


def handle_llm_error(exc: Exception) -> None:
    if isinstance(exc, ProviderConfigError):
        st.warning(f"Configuration needed: {exc}")
    elif isinstance(exc, AuthError):
        st.error(f"Invalid API key / unauthorized: {exc}")
    elif isinstance(exc, RateLimitError):
        st.warning(f"Rate limit reached: {exc}")
    elif isinstance(exc, StructuredOutputError):
        st.error(f"Validation failed after retries: {exc}")
    elif isinstance(exc, LLMClientError):
        st.error(f"Provider error: {exc}")
    else:
        st.error(f"Unexpected error: {exc}")


# ---------------------------------------------------------------------------
# Sidebar: Provider Switcher, Ephemeral Session Keys & Streaming Demo
# ---------------------------------------------------------------------------
if "session_api_keys" not in st.session_state:
    st.session_state["session_api_keys"] = {}
if "session_cf_token" not in st.session_state:
    st.session_state["session_cf_token"] = ""
if "session_cf_account_id" not in st.session_state:
    st.session_state["session_cf_account_id"] = ""


def _clear_session_keys() -> None:
    st.session_state["session_api_keys"] = {}
    st.session_state["session_cf_token"] = ""
    st.session_state["session_cf_account_id"] = ""
    for k in ("tmp_key_gemini", "tmp_key_groq", "tmp_key_openai", "tmp_cf_token", "tmp_cf_acct"):
        st.session_state[k] = ""


def _provider_badge(prov_key: str) -> str:
    tmp_val = st.session_state["session_api_keys"].get(prov_key, "").strip()
    if tmp_val:
        return "🔑 Tab Key"
    if is_provider_configured(prov_key):
        return "✅ .env Key"
    return "⚠️ No key"


with st.sidebar:
    st.title("Provider Switcher")
    provider_keys = list(PROVIDERS.keys())
    provider = st.selectbox(
        "LLM Provider",
        options=provider_keys,
        format_func=lambda k: f"{PROVIDERS[k].display_name} ({_provider_badge(k)})",
    )

    with st.expander("🔑 Temporary API Keys (This Tab Only)", expanded=False):
        st.caption(
            "Stored **only in this browser tab's memory** (`st.session_state`). "
            "Never saved to `.env`, disk, or logs — automatically wiped when you close or refresh the tab."
        )
        for pk in provider_keys:
            entered = st.text_input(
                f"{PROVIDERS[pk].display_name} Key",
                type="password",
                key=f"tmp_key_{pk}",
                placeholder="Optional temporary override...",
            )
            st.session_state["session_api_keys"][pk] = entered.strip()

        st.markdown("**Cloudflare Workers AI (Optional)**")
        st.session_state["session_cf_token"] = st.text_input(
            "Cloudflare API Token",
            type="password",
            key="tmp_cf_token",
            placeholder="Optional temporary token...",
        ).strip()
        st.session_state["session_cf_account_id"] = st.text_input(
            "Cloudflare Account ID",
            type="password",
            key="tmp_cf_acct",
            placeholder="Optional temporary account ID...",
        ).strip()

        st.button("Clear All Session Keys", on_click=_clear_session_keys, use_container_width=True)

    active_api_key_override: str | None = st.session_state["session_api_keys"].get(provider) or None
    active_cf_token: str | None = st.session_state["session_cf_token"] or None
    active_cf_account_id: str | None = st.session_state["session_cf_account_id"] or None

    if active_api_key_override:
        st.info(f"Using temporary browser-tab key for **{provider}** (cleared on tab close).")

    default_text_model = get_default_model(provider, vision=False)
    default_vision_model = get_default_model(provider, vision=True)
    active_model = st.text_input("Text / JSON Model ID", value=default_text_model)
    active_vision_model = st.text_input("Vision Model ID", value=default_vision_model)

    cf_ok = is_cloudflare_configured(
        cf_token_override=active_cf_token,
        cf_account_id_override=active_cf_account_id,
    )
    cf_source = "🔑 Tab Key" if (active_cf_token and active_cf_account_id) else ("✅ .env" if cf_ok else "⚠️ Not configured")
    st.caption(f"Cloudflare FLUX.1 schnell: {cf_source}")
    st.caption("Model IDs checked: 2026-12-27 • Temporary keys stay in RAM only.")

    with st.expander("Quick Streaming Test (TTFT)", expanded=False):
        stream_prompt = st.text_input("Test prompt", value="Give me 2 tips for keeping API keys safe.")
        if st.button("Stream Response", key="btn_stream"):
            try:
                gen, stats = stream_chat_with_stats(
                    provider=provider,
                    messages=[{"role": "user", "content": stream_prompt}],
                    model=active_model,
                    tool="streaming_sidebar",
                    api_key_override=active_api_key_override,
                )
                st.write_stream(gen)
                if stats:
                    st.caption(
                        f"TTFT: {stats.get('ttft_sec', 0):.2f}s | Total: {stats.get('latency_sec', 0):.2f}s | "
                        f"Tokens: {stats.get('total_tokens', 0)}"
                    )
            except Exception as exc:
                handle_llm_error(exc)

    st.divider()
    if CALLS_LOG_PATH.exists():
        raw_csv = CALLS_LOG_PATH.read_bytes()
        st.download_button(
            "Download calls_log.csv",
            data=raw_csv,
            file_name="calls_log.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Header & 5 Main Tabs
# ---------------------------------------------------------------------------
st.title("Multi-Provider AI Toolkit — GenAI PR 2")
st.caption(
    f"Active provider: **{PROVIDERS[provider].display_name}** | Text model: `{active_model}` | Vision model: `{active_vision_model}`"
)

tab_wa, tab_json, tab_quiz, tab_story, tab_vision = st.tabs(
    [
        "1. WhatsApp Reply Assistant",
        "2. JSON Generator",
        "3. Notes Quiz Maker",
        "4. Story Image Creator",
        "5. Invoice Extractor & Vision",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: WhatsApp Reply Assistant
# ---------------------------------------------------------------------------
with tab_wa:
    st.subheader("WhatsApp Reply Assistant")
    sample_chats = json.loads(SAMPLE_CHATS_PATH.read_text(encoding="utf-8")) if SAMPLE_CHATS_PATH.exists() else []
    preset_labels = ["Custom message"] + [f"#{c['id']} — {c['sender']} ({c['language']})" for c in sample_chats]
    chosen_preset = st.selectbox("Load a made-up test message", preset_labels)

    default_msg = "Bhai kal class miss ho gayi, Python notes bhej dega kya? Urgent hai submission!"
    default_rel = "friend"
    default_lang = "Hinglish"
    if chosen_preset != "Custom message":
        idx = preset_labels.index(chosen_preset) - 1
        item = sample_chats[idx]
        default_msg = item["message"]
        default_rel = item["relationship"]
        default_lang = item["language"]

    incoming_msg = st.text_area("Incoming message (fake/test data only)", value=default_msg, height=90)
    c1, c2, c3, c4 = st.columns(4)
    relationship = c1.selectbox(
        "Relationship",
        ["friend", "manager", "family", "client", "colleague", "neighbor", "roommate", "service"],
        index=["friend", "manager", "family", "client", "colleague", "neighbor", "roommate", "service"].index(default_rel)
        if default_rel in ["friend", "manager", "family", "client", "colleague", "neighbor", "roommate", "service"]
        else 0,
    )
    tone = c2.selectbox("Tone", ["friendly", "professional", "polite", "empathetic", "humorous", "assertive"])
    language = c3.selectbox(
        "Reply Language",
        ["English", "Hindi", "Gujarati", "Hinglish"],
        index=["English", "Hindi", "Gujarati", "Hinglish"].index(default_lang)
        if default_lang in ["English", "Hindi", "Gujarati", "Hinglish"]
        else 0,
    )
    length = c4.selectbox("Reply Length", ["short (1 line)", "medium (2-3 lines)", "detailed (4+ lines)"])

    if st.button("Generate 3 Replies", type="primary", key="btn_wa"):
        if not incoming_msg.strip():
            st.warning("Please enter an incoming message.")
        else:
            with st.spinner("Generating validated replies..."):
                try:
                    prompt = (
                        f"Analyze this incoming WhatsApp message and suggest exactly 3 distinct reply options in JSON.\n"
                        f"Incoming message: {incoming_msg}\n"
                        f"Sender relationship: {relationship}\n"
                        f"Desired tone: {tone}\n"
                        f"Reply language: {language}\n"
                        f"Target length: {length}\n"
                        "Include `incoming_sentiment` (label, confidence 0-1, reasons) and 3 reply options."
                    )
                    result, meta = get_structured(
                        WhatsAppReplyResponse,
                        [{"role": "user", "content": prompt}],
                        provider=provider,
                        model=active_model,
                        tool="whatsapp_reply",
                        api_key_override=active_api_key_override,
                    )
                    sent = result.incoming_sentiment
                    st.info(
                        f"**Incoming Sentiment:** `{sent.label}` (confidence: {sent.confidence:.2f}) — "
                        f"{'; '.join(sent.reasons)}"
                    )
                    cols = st.columns(3)
                    for col, opt in zip(cols, result.replies):
                        with col:
                            st.markdown(f"**{opt.style_label}**")
                            st.code(opt.reply_text, language=None)
                    show_metrics(meta)
                except Exception as exc:
                    handle_llm_error(exc)


# ---------------------------------------------------------------------------
# Tab 2: JSON Generator
# ---------------------------------------------------------------------------
with tab_json:
    st.subheader("Structured JSON Dataset Generator")
    dataset_desc = st.text_area(
        "Describe the dataset you want",
        value="A fake dataset of 5 Indian college students with fields: name, branch, semester (1-8), gpa (0-10), favorite_skill.",
        height=90,
    )
    row_count = st.slider("Row count", min_value=1, max_value=25, value=5)

    if st.button("Generate Validated JSON", type="primary", key="btn_json"):
        with st.spinner("Generating and validating JSON dataset..."):
            try:
                prompt = (
                    f"Generate a realistic fictional dataset in JSON with EXACTLY {row_count} rows.\n"
                    f"Description: {dataset_desc}\n"
                    "Use only made-up placeholder values—no real personal data."
                )
                dataset, meta = get_structured(
                    GeneratedDataset,
                    [{"role": "user", "content": prompt}],
                    provider=provider,
                    model=active_model,
                    tool="json_generator",
                    api_key_override=active_api_key_override,
                )
                st.success(f"Generated **{dataset.dataset_name}** ({len(dataset.rows)} rows validated)")
                st.dataframe(pd.DataFrame(dataset.rows), use_container_width=True)
                json_bytes = json.dumps(dataset.rows, indent=2, ensure_ascii=False).encode("utf-8")
                c1, c2 = st.columns(2)
                c1.download_button(
                    "Download JSON Array",
                    data=json_bytes,
                    file_name=f"{dataset.dataset_name.lower().replace(' ', '_')}.json",
                    mime="application/json",
                )
                c2.download_button(
                    "Download CSV",
                    data=pd.DataFrame(dataset.rows).to_csv(index=False).encode("utf-8"),
                    file_name=f"{dataset.dataset_name.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )
                show_metrics(meta)
            except Exception as exc:
                handle_llm_error(exc)


# ---------------------------------------------------------------------------
# Tab 3: Notes Quiz Maker
# ---------------------------------------------------------------------------
with tab_quiz:
    st.subheader("Notes Quiz Maker (Interactive Scoring)")
    if st.button("Load Sample Study Notes (~420 words)", key="btn_load_notes") and SAMPLE_NOTES_PATH.exists():
        st.session_state["quiz_notes_input"] = SAMPLE_NOTES_PATH.read_text(encoding="utf-8")

    notes_text = st.text_area(
        "Paste 200-800 words of study notes",
        value=st.session_state.get("quiz_notes_input", SAMPLE_NOTES_PATH.read_text(encoding="utf-8") if SAMPLE_NOTES_PATH.exists() else ""),
        height=200,
    )
    word_count = len(notes_text.split())
    st.caption(f"Word count: **{word_count}** (target: 200–800 words)")
    num_questions = st.slider("Number of MCQs", min_value=3, max_value=10, value=5)

    if st.button("Generate Quiz", type="primary", key="btn_quiz"):
        if word_count < 30:
            st.warning("Please paste at least a short paragraph of notes.")
        else:
            with st.spinner("Generating grounded MCQs..."):
                try:
                    prompt = (
                        f"Create EXACTLY {num_questions} multiple-choice questions (MCQs) in JSON based ONLY "
                        "on the study notes below. Every question MUST be directly answerable from the notes.\n"
                        "Each question needs 4 distinct options, `correct_index` (0-3), and a short `explanation` citing the notes.\n\n"
                        f"STUDY NOTES:\n{notes_text}"
                    )
                    quiz, meta = get_structured(
                        QuizSet,
                        [{"role": "user", "content": prompt}],
                        provider=provider,
                        model=active_model,
                        tool="quiz_maker",
                        api_key_override=active_api_key_override,
                    )
                    st.session_state["active_quiz"] = quiz.model_dump()
                    st.session_state["active_quiz_meta"] = meta
                    st.session_state["quiz_submitted"] = False
                except Exception as exc:
                    handle_llm_error(exc)

    if "active_quiz" in st.session_state:
        quiz_data = st.session_state["active_quiz"]
        st.markdown(f"### Quiz: {quiz_data['topic']}")
        user_answers: list[int] = []
        for idx, q in enumerate(quiz_data["questions"]):
            choice = st.radio(
                f"Q{idx + 1}. {q['question']}",
                options=list(range(len(q["options"]))),
                format_func=lambda i, opts=q["options"]: f"{chr(65 + i)}. {opts[i]}",
                key=f"quiz_q_{idx}",
            )
            user_answers.append(choice)

        if st.button("Submit & Score Quiz", key="btn_score_quiz"):
            st.session_state["quiz_submitted"] = True

        if st.session_state.get("quiz_submitted"):
            score = 0
            for idx, (q, ans) in enumerate(zip(quiz_data["questions"], user_answers)):
                correct = q["correct_index"]
                if ans == correct:
                    score += 1
                    st.success(f"Q{idx + 1}: Correct! {q['explanation']}")
                else:
                    st.error(
                        f"Q{idx + 1}: Incorrect (correct: **{chr(65 + correct)}. {q['options'][correct]}**). {q['explanation']}"
                    )
            total_q = len(quiz_data["questions"])
            st.metric("Final Score", f"{score} / {total_q} ({(score / total_q) * 100:.0f}%)")
        if "active_quiz_meta" in st.session_state:
            show_metrics(st.session_state["active_quiz_meta"])


# ---------------------------------------------------------------------------
# Tab 4: Story Image Creator (Resumable Chain)
# ---------------------------------------------------------------------------
with tab_story:
    st.subheader("Story Image Creator (API Chaining + Checkpoint Resume)")
    c1, c2, c3 = st.columns([3, 2, 1])
    story_idea = c1.text_input(
        "Story idea",
        value="A curious little red fox discovers a tiny lantern floating near a river and follows it to a hidden library.",
    )
    story_style = c2.text_input("Art style", value="warm watercolor storybook illustration")
    num_scenes = c3.selectbox("Scenes", [3, 4], index=0)

    use_cf = st.checkbox(
        "Call Cloudflare Workers AI (FLUX.1 schnell) for real images",
        value=is_cloudflare_configured(
            cf_token_override=active_cf_token,
            cf_account_id_override=active_cf_account_id,
        ),
        help="When disabled or missing Cloudflare credentials, clean placeholder PNGs are saved so you can still test the chain end-to-end.",
    )

    saved_ckpts = list_saved_checkpoints()
    resume_choice = st.selectbox(
        "Resume from saved checkpoint (optional)",
        options=["Start new story"] + [str(p) for p in saved_ckpts],
    )

    if st.button("Run Story Chain", type="primary", key="btn_story"):
        status_box = st.container()
        status_lines: list[str] = []

        def on_status(step: str, status: str, detail: str) -> None:
            icon = {"running": "⏳", "done": "✅", "skipped": "⏭️", "resumed": "♻️", "fallback": "⚠️"}.get(status, "•")
            status_lines.append(f"{icon} **{step}** — {detail}")
            status_box.markdown("\n\n".join(status_lines))

        with st.spinner("Running chained story pipeline..."):
            try:
                resume_path = None if resume_choice == "Start new story" else Path(resume_choice)
                state = run_story_chain(
                    idea=story_idea,
                    style=story_style,
                    num_scenes=num_scenes,
                    provider=provider,
                    model=active_model,
                    use_cloudflare_images=use_cf,
                    resume_checkpoint=resume_path,
                    on_status=on_status,
                    api_key_override=active_api_key_override,
                    cf_token_override=active_cf_token,
                    cf_account_id_override=active_cf_account_id,
                )
                st.session_state["last_story_state"] = state
            except Exception as exc:
                handle_llm_error(exc)

    if "last_story_state" in st.session_state:
        st_state = st.session_state["last_story_state"]
        story_obj = st_state["story"]
        st.markdown(f"### {story_obj['title']}")
        st.caption(f"**Character Anchor:** {story_obj['character_description']}")
        for scene in story_obj["scenes"]:
            num = str(scene["scene_number"])
            img_info = st_state["images"].get(num, {})
            with st.expander(f"Scene {num}: {scene['title']}", expanded=True):
                cols = st.columns([1, 1])
                if img_info.get("path") and Path(img_info["path"]).exists():
                    cols[0].image(img_info["path"], use_container_width=True)
                cols[1].write(scene["narration"])
                cols[1].caption(f"Prompt used: {img_info.get('prompt', '')}")
                if img_info.get("is_placeholder"):
                    cols[1].warning(f"Placeholder image used: {img_info.get('error', '')}")
        html_file = st_state.get("storybook_html")
        if html_file and Path(html_file).exists():
            st.download_button(
                "Download Storybook HTML",
                data=Path(html_file).read_bytes(),
                file_name="storybook.html",
                mime="text/html",
            )
        metrics = st_state.get("metrics", {})
        show_metrics(
            {
                "input_tokens": metrics.get("input_tokens", 0),
                "output_tokens": metrics.get("output_tokens", 0),
                "latency_sec": metrics.get("latency_sec", 0.0),
                "estimated_cost_usd": metrics.get("cost_usd", 0.0),
                "retries": 0,
            }
        )


# ---------------------------------------------------------------------------
# Tab 5: Invoice Extractor & Vision Tools
# ---------------------------------------------------------------------------
with tab_vision:
    st.subheader("Project 3: Invoice Extractor + Vision Tools")
    vision_mode = st.radio(
        "Select Vision Tool",
        ["Invoice Extractor (Batch + Math Check)", "Image Describer", "Document Analyzer", "Compare 2 Images"],
        horizontal=True,
    )

    if vision_mode == "Invoice Extractor (Batch + Math Check)":
        st.caption(
            "Deterministically verifies `sum(line_items) == subtotal` and `subtotal + tax == total` (tolerance: 0.01). "
            "Discrepancies are flagged for human review."
        )
        uploaded_files = st.file_uploader(
            "Upload invoice images (PNG/JPG)", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True
        )
        col_a, col_b = st.columns(2)
        run_uploaded = col_a.button("Extract Uploaded Invoices", type="primary", key="btn_inv_up")
        run_samples = col_b.button("Run Built-in Synthetic Invoices (data/invoices/)", key="btn_inv_sample")

        items_to_run: list[tuple[str, bytes, str]] = []
        if run_uploaded and uploaded_files:
            for f in uploaded_files:
                items_to_run.append((f.name, f.read(), guess_mime_type(f.name)))
        elif run_samples:
            sample_paths = sorted(INVOICE_DIR.glob("*.png")) + sorted(INVOICE_DIR.glob("*.jpg"))
            for p in sample_paths:
                items_to_run.append((p.name, p.read_bytes(), guess_mime_type(p.name)))
            if not items_to_run:
                st.warning("No invoice images found in `data/invoices/`. Run `python scripts/generate_sample_invoices.py` first.")

        if items_to_run:
            gt_map = load_ground_truth(GROUND_TRUTH_PATH)
            extracted_records: list[dict[str, Any]] = []
            accuracy_rows: list[dict[str, Any]] = []

            for fname, img_bytes, mime in items_to_run:
                with st.spinner(f"Extracting {fname}..."):
                    try:
                        inv, audit, meta = extract_invoice(
                            img_bytes,
                            mime_type=mime,
                            provider=provider,
                            model=active_vision_model,
                            api_key_override=active_api_key_override,
                        )
                        extracted_records.append({"filename": fname, "invoice": inv, "audit": audit, "meta": meta})
                        with st.expander(
                            f"{fname} — {'⚠️ NEEDS HUMAN REVIEW' if audit['needs_human_review'] else '✅ Math Verified'}",
                            expanded=True,
                        ):
                            c1, c2 = st.columns([1, 2])
                            c1.image(img_bytes, use_container_width=True)
                            c2.json(inv.model_dump())
                            if audit["needs_human_review"]:
                                c2.error("Flagged for human review:\n- " + "\n- ".join(audit["review_reasons"]))
                            else:
                                c2.success(
                                    f"Checks passed: line sum = {audit['line_sum']:.2f}, "
                                    f"subtotal + tax = {audit['expected_total']:.2f}"
                                )
                            show_metrics(meta)

                        if fname in gt_map:
                            field_scores = evaluate_invoice_fields(inv, gt_map[fname])
                            row = {"filename": fname, **{k: ("PASS" if v else "FAIL") for k, v in field_scores.items()}}
                            row["accuracy_pct"] = round(sum(field_scores.values()) / len(field_scores) * 100, 1)
                            accuracy_rows.append(row)
                    except Exception as exc:
                        handle_llm_error(exc)

            if extracted_records:
                df_inv = invoice_results_to_dataframe(extracted_records)
                st.markdown("#### Extracted Invoices Summary")
                st.dataframe(df_inv, use_container_width=True)
                st.download_button(
                    "Export Invoices to CSV",
                    data=df_inv.to_csv(index=False).encode("utf-8"),
                    file_name="extracted_invoices.csv",
                    mime="text/csv",
                )
            if accuracy_rows:
                st.markdown("#### Ground-Truth Field Accuracy")
                df_acc = pd.DataFrame(accuracy_rows)
                st.dataframe(df_acc, use_container_width=True)

    elif vision_mode == "Image Describer":
        up = st.file_uploader("Upload an image to describe", type=["png", "jpg", "jpeg", "webp"], key="desc_up")
        if up and st.button("Describe Image", type="primary", key="btn_desc"):
            img_bytes = up.read()
            st.image(img_bytes, width=360)
            with st.spinner("Analyzing image..."):
                try:
                    desc, meta = describe_image(
                        img_bytes,
                        guess_mime_type(up.name),
                        provider,
                        active_vision_model,
                        api_key_override=active_api_key_override,
                    )
                    st.markdown(f"**Brief:** {desc.brief}")
                    st.markdown(f"**Standard:** {desc.standard}")
                    st.markdown(f"**Detailed:** {desc.detailed}")
                    st.code(f'alt="{desc.alt_text}"', language="html")
                    show_metrics(meta)
                except Exception as exc:
                    handle_llm_error(exc)

    elif vision_mode == "Document Analyzer":
        sample_ticket = DATA_DIR / "vision_samples" / "sample_ticket.png"
        up = st.file_uploader("Upload ticket/menu/marksheet photo", type=["png", "jpg", "jpeg", "webp"], key="doc_up")
        use_sample_ticket = st.checkbox("Use built-in mock railway ticket", value=up is None and sample_ticket.exists())
        if st.button("Analyze Document", type="primary", key="btn_doc"):
            if up:
                img_bytes, mime = up.read(), guess_mime_type(up.name)
            elif use_sample_ticket and sample_ticket.exists():
                img_bytes, mime = sample_ticket.read_bytes(), "image/png"
            else:
                st.warning("Upload an image or enable the sample mock ticket.")
                img_bytes, mime = b"", "image/png"
            if img_bytes:
                st.image(img_bytes, width=420)
                with st.spinner("Reading document..."):
                    try:
                        doc, meta = analyze_document(
                            img_bytes,
                            mime,
                            provider,
                            active_vision_model,
                            api_key_override=active_api_key_override,
                        )
                        st.markdown(f"**Document Type:** {doc.document_type}")
                        st.markdown("**Key Facts:**")
                        for f in doc.key_facts:
                            st.write(f"- {f}")
                        st.markdown("**3 Questions You Could Ask:**")
                        for q in doc.questions:
                            st.write(f"- {q}")
                        show_metrics(meta)
                    except Exception as exc:
                        handle_llm_error(exc)

    else:
        c1, c2 = st.columns(2)
        up1 = c1.file_uploader("Image 1", type=["png", "jpg", "jpeg", "webp"], key="cmp1")
        up2 = c2.file_uploader("Image 2", type=["png", "jpg", "jpeg", "webp"], key="cmp2")
        cmp_q = st.text_input(
            "Comparison question",
            value="Compare these two images: similarities, key differences, and main takeaway.",
        )
        if st.button("Compare Images", type="primary", key="btn_cmp"):
            if not (up1 and up2):
                st.warning("Please upload both images.")
            else:
                b1, b2 = up1.read(), up2.read()
                c1.image(b1, use_container_width=True)
                c2.image(b2, use_container_width=True)
                with st.spinner("Comparing images..."):
                    try:
                        res = compare_two_images(
                            (b1, guess_mime_type(up1.name)),
                            (b2, guess_mime_type(up2.name)),
                            provider=provider,
                            model=active_vision_model,
                            question=cmp_q,
                            api_key_override=active_api_key_override,
                        )
                        st.markdown(res.content)
                        show_metrics(
                            {
                                "input_tokens": res.input_tokens,
                                "output_tokens": res.output_tokens,
                                "latency_sec": res.latency_sec,
                                "estimated_cost_usd": res.estimated_cost_usd,
                                "retries": 0,
                            }
                        )
                    except Exception as exc:
                        handle_llm_error(exc)


# ---------------------------------------------------------------------------
# Bottom Panel: Call Log Analytics (calls_log.csv)
# ---------------------------------------------------------------------------
st.divider()
with st.expander("Call Log Analytics (`calls_log.csv`)", expanded=False):
    if CALLS_LOG_PATH.exists():
        df_log = pd.read_csv(CALLS_LOG_PATH)
        if df_log.empty:
            st.info("No API calls logged yet. Run any tool above to populate `calls_log.csv`.")
        else:
            df_log["success_num"] = df_log["success"].astype(str).str.lower().isin(["true", "1"]).astype(int)
            summary = (
                df_log.groupby("provider", dropna=False)
                .agg(
                    calls=("success_num", "count"),
                    success_rate_pct=("success_num", lambda s: round(s.mean() * 100, 1)),
                    avg_latency_sec=("latency_sec", lambda s: round(pd.to_numeric(s, errors="coerce").mean(), 3)),
                    total_tokens=("total_tokens", "sum"),
                    total_est_cost_usd=("estimated_cost_usd", lambda s: round(pd.to_numeric(s, errors="coerce").sum(), 6)),
                    avg_retries=("retries", lambda s: round(pd.to_numeric(s, errors="coerce").mean(), 2)),
                )
                .reset_index()
            )
            st.dataframe(summary, use_container_width=True)
            valid_rows = summary[summary["calls"] > 0]
            if not valid_rows.empty:
                fastest = valid_rows.sort_values("avg_latency_sec").iloc[0]["provider"]
                cheapest = valid_rows.sort_values("total_est_cost_usd").iloc[0]["provider"]
                most_reliable = valid_rows.sort_values(["success_rate_pct", "avg_retries"], ascending=[False, True]).iloc[0]["provider"]
                k1, k2, k3 = st.columns(3)
                k1.metric("Fastest (avg latency)", fastest)
                k2.metric("Cheapest (est. cost)", cheapest)
                k3.metric("Most Valid / Reliable", most_reliable)
            st.bar_chart(summary.set_index("provider")["avg_latency_sec"])
            st.markdown("##### Recent Calls")
            st.dataframe(df_log.tail(25), use_container_width=True)
    else:
        st.info("`calls_log.csv` not found yet.")
