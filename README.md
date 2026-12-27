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
| **Default Text / JSON Model** | `gemini-2.5-flash` (lite: `gemini-2.5-flash-lite`) | `openai/gpt-oss-20b` (alt: `openai/gpt-oss-120b`) | `gpt-4o-mini` |
| **Default Vision Model** | `gemini-2.5-flash` | `qwen/qwen3.8-27b` (max 3 images/req) | `gpt-4o-mini` |
| **Image Generation** | No free tier for Gemini image models | Not offered | DALL-E 3 retired May 2026 → use **Cloudflare FLUX.1 schnell** (`@cf/black-forest-labs/flux-1-schnell`) |
| **Free Tier** | Yes (RPM/RPD limits; prompts may be used to improve models) | Yes (RPM/RPD/TPM caps; e.g. Llama models moved to Enterprise-only) | No free tier (prepaid min \$5) |
| **JSON Support** | `json_object` + native `response_mime_type='application/json'` & `response_schema` | `json_object` (prompt must mention `JSON`) | `json_object` + strict Structured Outputs |
| **Paid List Price (per 1M in / out)** | Flash: \$0.30 / \$2.50 · Flash-Lite: \$0.10 / \$0.40 | GPT-OSS-20B: \$0.17 / \$0.36 · GPT-OSS-120B: \$0.33 / \$0.71 · Qwen3.8-27B: \$0.80 / \$4.00 | GPT-4o-mini: \$0.15 / \$0.60 · GPT-4.1-mini: \$0.40 / \$1.60 |

### Monthly Cost Estimate — 1,000 WhatsApp Replies / Day
Assumptions: 30 days/month = 30,000 replies × (300 input tokens + 150 output tokens) = **9.0M input tokens + 4.5M output tokens**.

| Provider / Model | Input Cost (9M) | Output Cost (4.5M) | Monthly Paid Total | Free-Tier Reality |
| :--- | ---: | ---: | ---: | :--- |
| Gemini `2.5-flash-lite` | \$0.90 | \$1.80 | **\$2.70** | \$0 within free quota |
| Gemini `2.5-flash` | \$2.70 | \$11.25 | **\$13.95** | \$0 within free quota |
| Groq `openai/gpt-oss-20b` | \$1.53 | \$1.62 | **\$3.15** | \$0 within free quota (daily RPD cap) |
| Groq `openai/gpt-oss-120b` | \$2.97 | \$3.20 | **\$6.17** | \$0 within free quota (daily RPD cap) |
| OpenAI `gpt-4o-mini` | \$1.35 | \$2.70 | **\$4.05** | Prepaid required |

- **Student recommendation:** Use **Gemini 2.5 Flash-Lite / Flash (free tier)** for development and multimodal vision, paired with **Cloudflare FLUX.1 schnell** for free image generation.
- **Startup recommendation:** Start on paid **Gemini 2.5 Flash-Lite** or **GPT-4o-mini** for predictable SLAs, data-privacy guarantees (free tiers may train on inputs), and batch discounts.

---

## Results Tables (Populate After Running Live Experiments)

### 1. Token Study (`tiktoken` vs Provider Usage — Task 1)
| Language / Type | Characters | `tiktoken` Tokens | Chars / Token | Provider Usage (In Tokens) |
| :--- | ---: | ---: | ---: | ---: |
| English | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Hindi (Devanagari) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Gujarati | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Python Code | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Emoji | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### 2. JSON Mode Reliability (20 Runs Each — Task 4)
| Method | Parse Success % | Schema Valid % | Avg Latency (s) |
| :--- | ---: | ---: | ---: |
| Prompt-only JSON | _TBD_ | _TBD_ | _TBD_ |
| OpenAI-compat `json_object` (Gemini) | _TBD_ | _TBD_ | _TBD_ |
| Native Gemini `response_schema` | _TBD_ | _TBD_ | _TBD_ |
| Groq `json_object` | _TBD_ | _TBD_ | _TBD_ |

### 3. Pydantic Retry Loop Statistics (Task 5)
| Test Set | Attempt 1 Valid | Attempt 2 Valid | Attempt 3 Valid | Failed |
| :--- | ---: | ---: | ---: | ---: |
| Forced bad output (mock test) | 0 | 0 | 1 | 0 |
| 20 real calls (`get_structured`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### 4. Invoice Extractor Accuracy (6 Invoices — Task 9)
See `data/invoices/ground_truth.json` (add 3 public sample templates alongside the 3 synthetic invoices).

| Invoice | Vendor | Inv # | Date | Currency | Line Count | Subtotal | Tax | Total | Human Review Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `inv_01_brightbyte.png` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Expected: Clean |
| `inv_02_spicegarden.png` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Expected: Clean |
| `inv_03_pixelcraft.png` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | Expected: Flagged (+5.00 mismatch) |
| `inv_04_public_sample.png` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `inv_05_public_sample.png` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `inv_06_public_sample.png` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### 5. Provider Call Log Summary (`calls_log.csv` — Task 10)
| Provider | Calls | Success % | Avg Latency (s) | Est. Total Cost | Winner |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `gemini` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `groq` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `cloudflare` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## Screenshots & Video

- **Screenshots checklist:** see [`screenshots/README.md`](screenshots/README.md) (OpenAI platform tour + 6 live app screenshots).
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
