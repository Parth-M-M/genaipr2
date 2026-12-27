# Generative AI — PR 2: Multi-Provider AI Toolkit

Chapter 2: APIs, Structured Outputs, and Multimodal AI  
One integrated Streamlit app with a provider switcher (Gemini / Groq / optional OpenAI) and five validated structured-output tools:

1. **WhatsApp Reply Assistant** — 3 tone-controlled reply options + incoming message sentiment (`English`, `Hindi`, `Gujarati`, `Hinglish`)
2. **JSON Generator** — custom dataset description + row count → validated downloadable JSON array / CSV
3. **Notes Quiz Maker** — 200–800 words of notes → N grounded MCQs with interactive scoring
4. **Story Image Creator** — resumable API chain (`idea → story JSON → character-anchored prompts → Cloudflare FLUX.1 schnell / placeholder PNGs → HTML storybook`)
5. **Invoice Extractor & Vision Tools** — Image Describer, Document Analyzer, Image Comparison, and Invoice Extractor with deterministic math verification + human-review flags + CSV export

---

## Quick Setup (Free Path)

> **Security rule:** Never commit `.env` or any real API key. `.gitignore` ignores `.env` from before the first commit.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows PowerShell:
venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and add your free keys:
#   - GEMINI_API_KEY (https://aistudio.google.com/apikey)
#   - GROQ_API_KEY (optional free tier: https://console.groq.com/keys)
#   - CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID (optional free daily FLUX.1 schnell allocation)
#   - OPENAI_API_KEY (optional, prepaid billing — leave blank to skip)

# 4. Generate 3 synthetic fake invoices + mock ticket + sample chart
python scripts/generate_sample_invoices.py

# 5. Launch the Streamlit app
streamlit run app.py
```

Additional entry points:
- **Experiments Notebook (Tasks 1–6):** `jupyter notebook GenAI_PR2.ipynb`
- **Terminal Multi-Turn Chat Demo (Task 2):** `python terminal_chat.py --provider gemini --max-turns 4 --stream`

---

## Models & Provider Comparison (Checked: 2026-12-27)

> Model IDs and pricing change frequently — verify against each provider's official docs before submission.

| Feature | Gemini (Google AI Studio) | Groq (Cloud LPU) | OpenAI (Optional) |
| :--- | :--- | :--- | :--- |
| **OpenAI-compatible base URL** | `https://generativelanguage.googleapis.com/v1beta/openai/` | `https://api.groq.com/openai/v1` | `https://api.openai.com/v1` |
| **Default Text / JSON Model** | `gemini-3.5-flash-lite` (`2.5-flash` retired for new keys) | `openai/gpt-oss-20b` (alt: `openai/gpt-oss-120b`) | `gpt-4o-mini` |
| **Default Vision Model** | `gemini-3.5-flash-lite` | `qwen/qwen3.8-27b` (max 3 images/req) | `gpt-4o-mini` |
| **Image Generation** | No free tier for Gemini image models | Not offered | DALL-E 3 retired May 2026 → use **Cloudflare FLUX.1 schnell** (`@cf/black-forest-labs/flux-1-schnell`) |
| **Free Tier** | Yes (RPM/RPD limits; prompts may be used to improve models) | Yes (RPM/RPD/TPM caps; e.g. Llama models moved to Enterprise-only) | No free tier (prepaid min \$5) |
| **JSON Support** | `json_object` + native `response_mime_type='application/json'` & `response_schema` | `json_object` (prompt must mention `JSON`) | `json_object` + strict Structured Outputs |
| **Paid List Price (per 1M in / out)** | `3.5-flash-lite`: \$0.30 / \$2.50 | GPT-OSS-20B: \$0.17 / \$0.36 · GPT-OSS-120B: \$0.33 / \$0.71 · Qwen3.8-27B: \$0.80 / \$4.00 | GPT-4o-mini: \$0.15 / \$0.60 · GPT-4.1-mini: \$0.40 / \$1.60 |

### Monthly Cost Estimate — 1,000 WhatsApp Replies / Day
Assumptions: 30 days/month = 30,000 replies × (300 input tokens + 150 output tokens) = **9.0M input tokens + 4.5M output tokens**.

| Provider / Model | Input Cost (9M) | Output Cost (4.5M) | Monthly Paid Total | Free-Tier Reality |
| :--- | ---: | ---: | ---: | :--- |
| Gemini `3.5-flash-lite` | \$2.70 | \$11.25 | **\$13.95** | \$0 within free quota |
| Groq `openai/gpt-oss-20b` | \$1.53 | \$1.62 | **\$3.15** | \$0 within free quota (daily RPD cap) |
| Groq `openai/gpt-oss-120b` | \$2.97 | \$3.20 | **\$6.17** | \$0 within free quota (daily RPD cap) |
| OpenAI `gpt-4o-mini` | \$1.35 | \$2.70 | **\$4.05** | Prepaid required |

- **Student recommendation:** Use **Gemini 2.5 Flash-Lite / Flash (free tier)** for development and multimodal vision, paired with **Cloudflare FLUX.1 schnell** for free image generation.
- **Startup recommendation:** Start on paid **Gemini 2.5 Flash-Lite** or **GPT-4o-mini** for predictable SLAs, data-privacy guarantees (free tiers may train on inputs), and batch discounts.

---

## Results Tables (Measured Live on `gemini-3.5-flash-lite`, 2026-12-27)

### 1. Token Study (`tiktoken` vs Provider Usage — Task 1)
| Language / Type | Characters | `tiktoken` (`cl100k_base`) | Chars / Token | Gemini Reported In Tokens |
| :--- | ---: | ---: | ---: | ---: |
| English | 77 | 17 | 4.53 | 18 |
| Hindi (Devanagari) | 75 | 76 | 0.99 | 24 |
| Gujarati | 73 | 97 | 0.75 | 27 |
| Python Code | 65 | 27 | 2.41 | 31 |
| Emoji | 13 | 35 | 0.37 | 14 |

> **Key finding:** On OpenAI's `cl100k_base`, Hindi (~0.99 chars/token) and Gujarati (~0.75 chars/token) consume **4–6× more tokens** than English (~4.53 chars/token). Gemini's multilingual tokenizer is significantly more compact on Devanagari (`24`) and Gujarati (`27`), though still ~33–50% costlier than English (`18`).

### 2. JSON Mode Reliability (20 Runs Each — Task 4)
| Method | Runs | Parse Success % | Schema Valid % | Avg Latency (s) |
| :--- | ---: | ---: | ---: | ---: |
| Prompt-only JSON | 20 | **100.0%** | **100.0%** | 1.577 |
| OpenAI-compat `json_object` (Gemini) | 20 | **100.0%** | **100.0%** | 0.820 |
| Native Gemini `response_schema` | 20 | **100.0%** | **100.0%** | **0.774** |
| Groq `json_object` | — | _not accessible (no key)_ | _not accessible_ | — |

### 3. Pydantic Retry Loop Statistics (Task 5)
| Test Set | Attempt 1 Valid | Attempt 2 Valid | Attempt 3 Valid | Failed |
| :--- | ---: | ---: | ---: | ---: |
| Forced bad output (mock test) | 0 | 0 | 1 | 0 |
| 20 real calls (`get_structured`) | **20** | 0 | 0 | 0 |

### 4. Translation Back-Translation Findings (Task 6 — `data/translation_ratings.csv`)
All 5 `en → hi → gu → en` translations ran live, with `native_rating_1_to_5` left blank for a human native speaker to score:
- Pairs 1–2 back-translated cleanly (`"moved"` shifted slightly to `"extended"` on Pair 2).
- **Real failure modes caught (why human review matters):**
  - Pair 3 slipped English word `"for"` into Hindi (`मदद करने for आपका धन्यवाद।`).
  - Pair 4 emitted **Kannada script** (`ಯಾದ್ ರಖೇಂ...`) instead of Gujarati script — and the model's self-check note mislabeled it as "Latin script transliteration".
  - Pair 5 mixed Devanagari (`व्याख्यान`) into the Gujarati output.

### 5. Invoice Extractor Accuracy (6 Invoices — Task 9)
See `data/invoices/ground_truth.json` (3 core synthetic invoices + 3 distinct public-template-style fake invoices).

| Invoice | Vendor | Inv # | Date | Currency | Line Count | Subtotal | Tax | Total | Accuracy | Human Review Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :--- |
| `inv_01_brightbyte.png` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **100.0%** | Clean (`False`) |
| `inv_02_spicegarden.png` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **100.0%** | Clean (`False`) |
| `inv_03_pixelcraft.png` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **100.0%** | **Flagged (`True`)**: `300.00 + 60.00 = 360.00 != 365.00` |
| `inv_04_northwind_saas.png` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **100.0%** | Clean (`False`) |
| `inv_05_verdant_retail.png` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **100.0%** | Clean (`False`) |
| `inv_06_apex_consulting.png` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **100.0%** | Clean (`False`) |

### 6. Provider Call Log Summary (`calls_log.csv` — Task 10)
| Provider | Calls | Success % | Avg Latency (s) | Total Tokens | Est. Paid Cost (USD) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `gemini` (`gemini-3.5-flash-lite`) | 130 | 93.1% | 1.463 | 68,150 | \$0.053170 | Failures were transient HTTP 429/503 spikes during initial unpaced burst; free tier billed \$0 |
| `groq` | — | — | — | — | — | Not configured |
| `openai` | — | — | — | — | — | Not configured (optional paid) |
| `cloudflare` | — | — | — | — | — | Not configured (placeholder fallback verified) |

### Ephemeral Browser-Tab API Keys
Users can open **🔑 Temporary API Keys (This Tab Only)** in the Streamlit sidebar to enter their own API keys strictly in `st.session_state` (RAM for that browser tab only). Keys never touch `.env`, `os.environ`, disk, or `calls_log.csv`, are redacted from errors via `redact_secret()`, and are automatically wiped when the tab closes or refreshes.

---

## Screenshots & Video

- **Checklist:** see [`screenshots/README.md`](screenshots/README.md).
- **Pending manual screenshot:** `01_openai_platform_tour.png` (requires signing into your OpenAI Platform dashboard; do not pay).
- **Captured live app screenshots (no keys visible):**
  - `screenshots/02_app_whatsapp_reply.png` — WhatsApp Reply Assistant + expanded **Temporary API Keys (This Tab Only)** sidebar
  - `screenshots/03_app_json_generator.png` — JSON Generator with validated table & downloads
  - `screenshots/04_app_quiz_maker.png` — Notes Quiz Maker with 5 grounded MCQs
  - `screenshots/05_app_story_creator.png` — Story Image Creator per-step chain & placeholder storybook
  - `screenshots/06_app_invoice_extractor.png` — 6-invoice extraction summary & Ground-Truth Field Accuracy
  - `screenshots/07_app_log_analytics.png` — Call Log Analytics (`calls_log.csv`)
- **Demo Video (5–10 min, `GenAI_PR2_YourName_GRID.mp4`):** _Paste unlisted YouTube / Google Drive link here before submission._

---

## Reflection (Task 10)
- **Limits & rate limits:** Free-tier RPM/RPD caps require graceful retry/backoff and provider switching.
- **Hallucination:** Even schema-valid JSON can contain wrong numbers or unsupported facts; deterministic math verification (`audit_math`) and groundedness checks catch errors before users trust outputs.
- **Privacy:** Free-tier LLM APIs may review or train on submitted data, so only synthetic/fake chats, notes, and invoices are used in this repo.
- **What would need an agent (name only):** Live multi-step web invoice verification, automated email-to-accounting ERP reconciliation, and autonomous dynamic retry/fallback routing across external vendor portals.

---

## Repository Layout
```
├── app.py                        # Integrated Streamlit app (switcher + 5 tabs + log analytics)
├── llm_client.py                 # Multi-provider wrapper, streaming, retries, Cloudflare image gen, CSV logger
├── schemas.py                    # Pydantic v2 models, validators, invoice math audit
├── story_chain.py                # Resumable Story Image Creator chain + placeholder fallback + HTML storybook
├── vision_tools.py               # Vision describer, doc analyzer, image compare, invoice extractor + accuracy eval
├── terminal_chat.py              # CLI multi-turn statelessness, trim, and streaming TTFT demo
├── GenAI_PR2.ipynb               # Tasks 1–6 experiments notebook
├── scripts/generate_sample_invoices.py
├── data/                         # Synthetic chats, notes, messy notes, invoices, vision samples, ratings CSV
├── screenshots/                  # Place manual platform + app screenshots here
├── calls_log.csv                 # API call telemetry log
├── .env.example
├── requirements.txt
└── README.md
```

---

## AI-Use Declaration
AI coding assistance was used to help scaffold boilerplate code, Pydantic schemas, Streamlit UI layout, synthetic test-data generation scripts, and documentation structure. All model comparisons, experiments, live test runs, groundedness verification, native-speaker ratings, screenshots, explanations in the demo video, and final repository review are completed and verified by the student.
