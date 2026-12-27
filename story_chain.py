"""Task 8: Story Image Creator — Resumable API chaining pipeline.

Chain:
  1. Idea + Style -> StoryDraft JSON (3-4 scenes + fixed character description)
  2. StoryDraft -> StoryImagePrompts JSON (character anchor repeated verbatim in every scene prompt)
  3. Scene prompts -> Cloudflare Workers AI FLUX.1 schnell (retry with exponential backoff)
  4. Save scene PNGs (or clean placeholder PNG + error log on failure)
  5. Checkpoint JSON after every step so interrupted chains can resume
  6. Export standalone HTML storybook page
"""

from __future__ import annotations

import html
import io
import json
import re
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

from llm_client import (
    ROOT_DIR,
    generate_image_cloudflare,
    get_structured,
)
from schemas import StoryDraft, StoryImagePrompts

STORIES_DIR = ROOT_DIR / "outputs" / "stories"
StatusCallback = Callable[[str, str, str], None]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:40] or "story"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def make_placeholder_png(scene_number: int, title: str, prompt: str, error_msg: str) -> bytes:
    """Create a legible PNG placeholder when image generation fails or is unconfigured."""
    img = Image.new("RGB", (768, 512), "#1e293b")
    draw = ImageDraw.Draw(img)
    h_font = _load_font(26, bold=True)
    b_font = _load_font(16, bold=False)
    s_font = _load_font(14, bold=False)

    draw.rectangle([20, 20, 748, 492], outline="#f59e0b", width=3)
    draw.text((44, 44), f"PLACEHOLDER — SCENE {scene_number}", fill="#fbbf24", font=h_font)
    draw.text((44, 88), title[:60], fill="#f8fafc", font=_load_font(20, bold=True))

    y = 140
    draw.text((44, y), "Image Prompt:", fill="#94a3b8", font=s_font)
    y += 24
    for line in textwrap.wrap(prompt, width=72)[:7]:
        draw.text((44, y), line, fill="#e2e8f0", font=b_font)
        y += 22

    y = 350
    draw.rectangle([40, y - 10, 728, 468], fill="#0f172a", outline="#ef4444", width=1)
    draw.text((54, y), "Generation Fallback Reason:", fill="#f87171", font=s_font)
    y += 24
    for line in textwrap.wrap(error_msg, width=76)[:3]:
        draw.text((54, y), line, fill="#fecaca", font=s_font)
        y += 20

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _save_bytes_as_png(raw_bytes: bytes, out_path: Path) -> None:
    """Normalize API image output (JPEG/PNG/WebP) into a clean PNG file."""
    img = Image.open(io.BytesIO(raw_bytes))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def _retry_with_backoff(
    fn: Callable[[], Any],
    *,
    max_attempts: int = 3,
    base_delay_sec: float = 1.0,
) -> tuple[Any, list[str]]:
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), errors
        except Exception as exc:
            msg = f"Attempt {attempt}/{max_attempts} failed: {exc}"
            errors.append(msg)
            # Don't waste retries on missing credentials
            if "missing" in str(exc).lower() or "authentication failed" in str(exc).lower():
                break
            if attempt < max_attempts:
                time.sleep(base_delay_sec * (2 ** (attempt - 1)))
    raise RuntimeError(" | ".join(errors))


def _write_checkpoint(path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _render_storybook_html(state: dict[str, Any], out_dir: Path) -> Path:
    story = state["story"]
    cards_html = []
    for scene in story["scenes"]:
        num = scene["scene_number"]
        img_info = state["images"].get(str(num), {})
        img_file = Path(img_info["path"]).name if img_info.get("path") else ""
        badge = (
            '<span class="badge warn">Placeholder</span>'
            if img_info.get("is_placeholder")
            else '<span class="badge ok">Generated</span>'
        )
        prompt_text = img_info.get("prompt", "")
        img_tag = f'<img src="{html.escape(img_file)}" alt="Scene {num}" />' if img_file else ""
        cards_html.append(
            f"""
            <article class="scene">
              <div class="scene-head">
                <h2>Scene {num}: {html.escape(scene["title"])}</h2>
                {badge}
              </div>
              {img_tag}
              <p class="narration">{html.escape(scene["narration"])}</p>
              <details>
                <summary>Image Prompt Used</summary>
                <p class="prompt">{html.escape(prompt_text)}</p>
              </details>
            </article>
            """
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(story["title"])} — Storybook</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 32px; }}
    main {{ max-width: 900px; margin: 0 auto; }}
    header {{ background: #0f172a; color: #fff; padding: 28px; border-radius: 14px; margin-bottom: 24px; }}
    header p {{ color: #cbd5e1; margin: 6px 0 0; }}
    .scene {{ background: #fff; border-radius: 12px; padding: 22px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(15,23,42,.08); }}
    .scene-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
    .scene img {{ width: 100%; border-radius: 10px; margin: 14px 0; }}
    .narration {{ font-size: 1.05rem; line-height: 1.6; }}
    .badge {{ font-size: .78rem; font-weight: 600; padding: 4px 10px; border-radius: 999px; }}
    .badge.ok {{ background: #dcfce7; color: #166534; }}
    .badge.warn {{ background: #fef3c7; color: #92400e; }}
    .prompt {{ font-size: .88rem; color: #475569; }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>{html.escape(story["title"])}</h1>
      <p>Style: {html.escape(story["style"])} &bull; Main Character: {html.escape(story["character_name"])}</p>
      <p><em>Character anchor: {html.escape(story["character_description"])}</em></p>
    </header>
    {"".join(cards_html)}
  </main>
</body>
</html>
"""
    html_path = out_dir / "storybook.html"
    html_path.write_text(doc, encoding="utf-8")
    return html_path


def list_saved_checkpoints() -> list[Path]:
    if not STORIES_DIR.exists():
        return []
    return sorted(STORIES_DIR.glob("*/checkpoint.json"), reverse=True)


def run_story_chain(
    idea: str,
    style: str = "watercolor storybook illustration",
    num_scenes: int = 3,
    provider: str = "gemini",
    model: str | None = None,
    use_cloudflare_images: bool = True,
    image_steps: int = 4,
    max_image_retries: int = 2,
    resume_checkpoint: Path | None = None,
    on_status: StatusCallback | None = None,
    api_key_override: str | None = None,
    cf_token_override: str | None = None,
    cf_account_id_override: str | None = None,
) -> dict[str, Any]:
    """Run (or resume) the full Story Image Creator chain with checkpointing and fallbacks."""

    def emit(step: str, status: str, detail: str) -> None:
        if on_status:
            on_status(step, status, detail)

    if resume_checkpoint and resume_checkpoint.exists():
        checkpoint_path = resume_checkpoint
        out_dir = checkpoint_path.parent
        state: dict[str, Any] = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        emit("Checkpoint", "resumed", f"Loaded {checkpoint_path.name}")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = STORIES_DIR / f"{stamp}_{_slugify(idea)}"
        out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = out_dir / "checkpoint.json"
        state = {
            "idea": idea,
            "style": style,
            "num_scenes": max(3, min(4, int(num_scenes))),
            "provider": provider,
            "model": model,
            "story": None,
            "image_prompts": None,
            "images": {},
            "errors": [],
            "metrics": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "latency_sec": 0.0, "cost_usd": 0.0},
            "out_dir": str(out_dir),
            "checkpoint_path": str(checkpoint_path),
            "storybook_html": None,
        }
        _write_checkpoint(checkpoint_path, state)

    # Step 1: Story JSON
    if not state.get("story"):
        emit("Step 1: Story JSON", "running", f"Generating {state['num_scenes']}-scene story draft...")
        story_prompt = (
            f"Create a short, heartwarming {state['num_scenes']}-scene children's story in JSON.\n"
            f"Story idea: {state['idea']}\n"
            f"Visual art style: {state['style']}\n"
            "Requirements:\n"
            f"- Return exactly {state['num_scenes']} scenes numbered 1..{state['num_scenes']}.\n"
            "- Write one vivid, specific `character_description` (age, outfit, colors, hair, key accessory) "
            "that will be copied verbatim into every scene's image prompt for visual consistency."
        )
        story_obj, meta = get_structured(
            StoryDraft,
            [{"role": "user", "content": story_prompt}],
            provider=provider,
            model=model,
            tool="story_draft",
            api_key_override=api_key_override,
        )
        state["story"] = story_obj.model_dump()
        for k, src in [("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"), ("total_tokens", "total_tokens"), ("latency_sec", "latency_sec"), ("cost_usd", "estimated_cost_usd")]:
            state["metrics"][k] = round(state["metrics"][k] + meta[src], 6)
        _write_checkpoint(checkpoint_path, state)
        emit("Step 1: Story JSON", "done", f"Created '{story_obj.title}' ({len(story_obj.scenes)} scenes)")
    else:
        emit("Step 1: Story JSON", "skipped", "Already completed in checkpoint")

    story_data = state["story"]
    char_anchor = story_data["character_description"]

    # Step 2: Consistent Image Prompts JSON
    if not state.get("image_prompts"):
        emit("Step 2: Image Prompts", "running", "Building character-consistent scene prompts...")
        prompts_req = (
            "Write detailed text-to-image prompts in JSON for every scene below.\n"
            f"Art Style (include in every prompt): {story_data['style']}\n"
            f"EXACT Character Description (MUST appear verbatim in EVERY scene prompt): {char_anchor}\n\n"
            f"Scenes JSON:\n{json.dumps(story_data['scenes'], indent=2)}"
        )
        prompts_obj, meta = get_structured(
            StoryImagePrompts,
            [{"role": "user", "content": prompts_req}],
            provider=provider,
            model=model,
            tool="story_prompts",
            api_key_override=api_key_override,
        )
        # Guarantee verbatim character anchor even if the model paraphrased slightly
        enforced_prompts = []
        for item in prompts_obj.prompts:
            text = item.prompt
            if char_anchor.lower()[:25] not in text.lower():
                text = f"{char_anchor}. {text}"
            if story_data["style"].lower() not in text.lower():
                text = f"{story_data['style']}: {text}"
            enforced_prompts.append({"scene_number": item.scene_number, "prompt": text})

        state["image_prompts"] = {
            "character_anchor": char_anchor,
            "prompts": enforced_prompts,
        }
        for k, src in [("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"), ("total_tokens", "total_tokens"), ("latency_sec", "latency_sec"), ("cost_usd", "estimated_cost_usd")]:
            state["metrics"][k] = round(state["metrics"][k] + meta[src], 6)
        _write_checkpoint(checkpoint_path, state)
        emit("Step 2: Image Prompts", "done", f"Prepared {len(enforced_prompts)} anchored prompts")
    else:
        emit("Step 2: Image Prompts", "skipped", "Already completed in checkpoint")

    # Step 3: Generate PNGs (with backoff retry + placeholder fallback)
    prompt_map = {p["scene_number"]: p["prompt"] for p in state["image_prompts"]["prompts"]}
    for scene in story_data["scenes"]:
        num = scene["scene_number"]
        key = str(num)
        existing = state["images"].get(key)
        if existing and Path(existing.get("path", "")).exists() and not existing.get("is_placeholder"):
            emit(f"Step 3.{num}: Scene {num} Image", "skipped", "Real image already saved in checkpoint")
            continue

        prompt_text = prompt_map.get(num, f"{story_data['style']}: {char_anchor}. {scene['visual_action']} in {scene['setting']}")
        out_png = out_dir / f"scene_{num}.png"
        if not use_cloudflare_images:
            reason = "Cloudflare image generation disabled (placeholder preview mode)."
            png_bytes = make_placeholder_png(num, scene["title"], prompt_text, reason)
            out_png.write_bytes(png_bytes)
            state["images"][key] = {
                "path": str(out_png),
                "prompt": prompt_text,
                "is_placeholder": True,
                "error": reason,
            }
            emit(f"Step 3.{num}: Scene {num} Image", "fallback", "Saved placeholder PNG")
            _write_checkpoint(checkpoint_path, state)
            continue

        emit(f"Step 3.{num}: Scene {num} Image", "running", "Calling Cloudflare FLUX.1 schnell...")
        try:
            (img_bytes, img_meta), _ = _retry_with_backoff(
                lambda p=prompt_text: generate_image_cloudflare(
                    p,
                    steps=image_steps,
                    cf_token_override=cf_token_override,
                    cf_account_id_override=cf_account_id_override,
                ),
                max_attempts=max_image_retries,
                base_delay_sec=1.5,
            )
            _save_bytes_as_png(img_bytes, out_png)
            state["images"][key] = {
                "path": str(out_png),
                "prompt": prompt_text,
                "is_placeholder": False,
                "latency_sec": img_meta.get("latency_sec"),
                "error": "",
            }
            emit(f"Step 3.{num}: Scene {num} Image", "done", f"Saved {out_png.name}")
        except Exception as exc:
            err_str = str(exc)
            state["errors"].append({"step": f"scene_{num}", "error": err_str})
            png_bytes = make_placeholder_png(num, scene["title"], prompt_text, err_str)
            out_png.write_bytes(png_bytes)
            state["images"][key] = {
                "path": str(out_png),
                "prompt": prompt_text,
                "is_placeholder": True,
                "error": err_str,
            }
            emit(f"Step 3.{num}: Scene {num} Image", "fallback", f"Placeholder used: {err_str[:90]}")
        _write_checkpoint(checkpoint_path, state)

    # Step 4: Render storybook HTML
    emit("Step 4: Storybook HTML", "running", "Assembling HTML storybook...")
    html_path = _render_storybook_html(state, out_dir)
    state["storybook_html"] = str(html_path)
    _write_checkpoint(checkpoint_path, state)
    emit("Step 4: Storybook HTML", "done", f"Saved {html_path.name}")
    return state
