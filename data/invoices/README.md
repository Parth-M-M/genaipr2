# Invoice Test Data (6 Total)

> Never use real invoices or personal data. All 6 invoices below are 100% fictional test documents.

## Batch 1 — Core Synthetic Fake Invoices (`scripts/generate_sample_invoices.py`)
1. `inv_01_brightbyte.png` — BrightByte Cloud Labs (USD, dark slate header layout)
2. `inv_02_spicegarden.png` — SpiceGarden Catering Co. (INR, GST 18%)
3. `inv_03_pixelcraft.png` — PixelCraft Design Studio (EUR, intentional +5.00 EUR arithmetic discrepancy to verify human-review flagging)

## Batch 2 — Varied Public-Template-Style Fake Invoices (`scripts/add_public_sample_invoices.py`)
4. `inv_04_northwind_saas.png` — Northwind Cloud Sync (USD, minimalist serif SaaS template)
5. `inv_05_verdant_retail.png` — Verdant Office Supplies (INR, boxed green retail GST template)
6. `inv_06_apex_consulting.png` — Apex Data Advisors (USD, side-stripe corporate blue B2B template)

Hand-typed ground truth for all 6 invoices is stored in `ground_truth.json`.
