"""Generate 3 additional varied public-template-style fake invoices (invoices #4, #5, #6).

Each uses a distinct layout, color palette, typography, and column structure
(minimalist SaaS, boxed retail GST, corporate blue B2B) to test Invoice Extractor
generalization across layouts while keeping 100% fictional test data.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
INVOICE_DIR = ROOT / "data" / "invoices"
GT_PATH = INVOICE_DIR / "ground_truth.json"


def _font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if serif:
        candidates = [
            "C:/Windows/Fonts/georgiab.ttf" if bold else "C:/Windows/Fonts/georgia.ttf",
            "C:/Windows/Fonts/timesbd.ttf" if bold else "C:/Windows/Fonts/times.ttf",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
        ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def render_minimal_saas(inv: dict, out_path: Path) -> None:
    """Layout 4: Clean white minimalist SaaS invoice template (serif title, thin hairlines)."""
    w, h = 900, 1060
    img = Image.new("RGB", (w, h), "#ffffff")
    d = ImageDraw.Draw(img)

    d.text((60, 55), inv["vendor"], fill="#111827", font=_font(32, bold=True, serif=True))
    d.text((60, 100), "Cloud Workspace Billing  •  Fictional Sample Template", fill="#6b7280", font=_font(15))
    d.text((w - 220, 58), "TAX INVOICE", fill="#374151", font=_font(22, bold=True))
    d.line([60, 140, w - 60, 140], fill="#111827", width=2)

    d.text((60, 168), f"No.: {inv['invoice_number']}", fill="#111827", font=_font(18, bold=True))
    d.text((340, 168), f"Issued: {inv['date']}", fill="#374151", font=_font(18))
    d.text((640, 168), f"Currency: {inv['currency']}", fill="#374151", font=_font(18))

    d.text((60, 224), "BILL TO", fill="#6b7280", font=_font(13, bold=True))
    d.text((60, 246), "Sample Org Labs (Fictional)", fill="#111827", font=_font(18))
    d.text((60, 272), "42 Demo Avenue, Suite 7", fill="#4b5563", font=_font(16))

    y = 350
    d.text((60, y), "ITEM", fill="#6b7280", font=_font(14, bold=True))
    d.text((490, y), "QTY", fill="#6b7280", font=_font(14, bold=True))
    d.text((590, y), "RATE", fill="#6b7280", font=_font(14, bold=True))
    d.text((740, y), "TOTAL", fill="#6b7280", font=_font(14, bold=True))
    d.line([60, y + 26, w - 60, y + 26], fill="#d1d5db", width=1)

    y += 48
    for it in inv["line_items"]:
        d.text((60, y), it["description"], fill="#111827", font=_font(18))
        d.text((496, y), str(it["quantity"]), fill="#111827", font=_font(18))
        d.text((590, y), f"{it['unit_price']:.2f}", fill="#111827", font=_font(18))
        d.text((740, y), f"{it['amount']:.2f}", fill="#111827", font=_font(18))
        y += 50
        d.line([60, y - 14, w - 60, y - 14], fill="#f3f4f6", width=1)

    ty = y + 40
    d.text((560, ty), "Subtotal", fill="#4b5563", font=_font(18))
    d.text((725, ty), f"{inv['currency']} {inv['subtotal']:.2f}", fill="#111827", font=_font(18))
    d.text((560, ty + 38), "Sales Tax (8%)", fill="#4b5563", font=_font(18))
    d.text((725, ty + 38), f"{inv['currency']} {inv['tax']:.2f}", fill="#111827", font=_font(18))
    d.line([560, ty + 78, w - 60, ty + 78], fill="#111827", width=2)
    d.text((560, ty + 96), "Amount Due", fill="#111827", font=_font(20, bold=True))
    d.text((710, ty + 96), f"{inv['currency']} {inv['total']:.2f}", fill="#111827", font=_font(20, bold=True))

    d.text((60, h - 70), "Synthetic minimalist invoice template for GenAI PR 2 testing only.", fill="#9ca3af", font=_font(14))
    img.save(out_path)


def render_retail_boxed(inv: dict, out_path: Path) -> None:
    """Layout 5: Emerald green boxed retail template (INR, GST breakdown)."""
    w, h = 900, 1080
    img = Image.new("RGB", (w, h), "#f0fdf4")
    d = ImageDraw.Draw(img)

    d.rectangle([36, 36, w - 36, h - 36], fill="#ffffff", outline="#166534", width=3)
    d.rectangle([36, 36, w - 36, 150], fill="#14532d")
    d.text((68, 62), inv["vendor"], fill="#ffffff", font=_font(30, bold=True))
    d.text((68, 106), "RETAIL SUPPLY INVOICE  |  FICTIONAL TEST DOCUMENT", fill="#bbf7d0", font=_font(14))

    d.rectangle([68, 178, 435, 290], outline="#86efac", width=2)
    d.text((86, 194), f"Invoice # : {inv['invoice_number']}", fill="#14532d", font=_font(18, bold=True))
    d.text((86, 228), f"Date      : {inv['date']}", fill="#1f2937", font=_font(17))
    d.text((86, 256), f"Currency  : {inv['currency']}", fill="#1f2937", font=_font(17))

    d.rectangle([465, 178, w - 68, 290], outline="#86efac", width=2)
    d.text((483, 194), "Customer (Fake):", fill="#14532d", font=_font(18, bold=True))
    d.text((483, 228), "Canvas Demo Campus", fill="#1f2937", font=_font(17))
    d.text((483, 256), "Surat, Gujarat (Test)", fill="#1f2937", font=_font(17))

    ty = 328
    d.rectangle([68, ty, w - 68, ty + 46], fill="#dcfce7", outline="#166534", width=1)
    d.text((84, ty + 13), "Item Description", fill="#14532d", font=_font(17, bold=True))
    d.text((470, ty + 13), "Qty", fill="#14532d", font=_font(17, bold=True))
    d.text((560, ty + 13), "Unit Price", fill="#14532d", font=_font(17, bold=True))
    d.text((710, ty + 13), "Line Amt", fill="#14532d", font=_font(17, bold=True))

    ry = ty + 46
    for it in inv["line_items"]:
        d.rectangle([68, ry, w - 68, ry + 54], outline="#d1d5db", width=1)
        d.text((84, ry + 16), it["description"], fill="#111827", font=_font(17))
        d.text((478, ry + 16), str(it["quantity"]), fill="#111827", font=_font(17))
        d.text((565, ry + 16), f"{it['unit_price']:.2f}", fill="#111827", font=_font(17))
        d.text((715, ry + 16), f"{it['amount']:.2f}", fill="#111827", font=_font(17))
        ry += 54

    sy = ry + 36
    d.rectangle([500, sy, w - 68, sy + 148], fill="#f0fdf4", outline="#166534", width=2)
    d.text((520, sy + 18), "Subtotal:", fill="#1f2937", font=_font(18))
    d.text((685, sy + 18), f"{inv['currency']} {inv['subtotal']:.2f}", fill="#111827", font=_font(18))
    d.text((520, sy + 56), "GST (12%):", fill="#1f2937", font=_font(18))
    d.text((685, sy + 56), f"{inv['currency']} {inv['tax']:.2f}", fill="#111827", font=_font(18))
    d.line([520, sy + 94, w - 84, sy + 94], fill="#166534", width=2)
    d.text((520, sy + 106), "Grand Total:", fill="#14532d", font=_font(20, bold=True))
    d.text((675, sy + 106), f"{inv['currency']} {inv['total']:.2f}", fill="#14532d", font=_font(20, bold=True))

    d.text((68, h - 84), "Public-style retail GST test template — zero real customer or GSTIN data.", fill="#6b7280", font=_font(14))
    img.save(out_path)


def render_corporate_b2b(inv: dict, out_path: Path) -> None:
    """Layout 6: Side-stripe corporate blue B2B template (USD, consulting retainer)."""
    w, h = 900, 1060
    img = Image.new("RGB", (w, h), "#ffffff")
    d = ImageDraw.Draw(img)

    d.rectangle([0, 0, 28, h], fill="#1d4ed8")
    d.text((68, 52), "INVOICE", fill="#1d4ed8", font=_font(40, bold=True))
    d.text((68, 108), inv["vendor"], fill="#0f172a", font=_font(24, bold=True))
    d.text((68, 140), "Strategy & Analytics Demo LLP (Fictional)", fill="#64748b", font=_font(15))

    d.rectangle([540, 52, w - 48, 166], fill="#eff6ff", outline="#93c5fd", width=1)
    d.text((560, 68), f"Invoice #: {inv['invoice_number']}", fill="#1e3a8a", font=_font(17, bold=True))
    d.text((560, 100), f"Date: {inv['date']}", fill="#1e293b", font=_font(17))
    d.text((560, 132), f"Currency: {inv['currency']}", fill="#1e293b", font=_font(17))

    y = 240
    d.text((68, y), "SERVICES DELIVERED", fill="#1d4ed8", font=_font(14, bold=True))
    y += 28
    d.rectangle([68, y, w - 48, y + 44], fill="#1e3a8a")
    d.text((86, y + 12), "Service Description", fill="#ffffff", font=_font(17, bold=True))
    d.text((500, y + 12), "Hrs/Qty", fill="#ffffff", font=_font(17, bold=True))
    d.text((600, y + 12), "Rate", fill="#ffffff", font=_font(17, bold=True))
    d.text((735, y + 12), "Amount", fill="#ffffff", font=_font(17, bold=True))

    ry = y + 44
    for idx, it in enumerate(inv["line_items"]):
        if idx % 2 == 1:
            d.rectangle([68, ry, w - 48, ry + 54], fill="#f8fafc")
        d.text((86, ry + 16), it["description"], fill="#0f172a", font=_font(17))
        d.text((518, ry + 16), str(it["quantity"]), fill="#0f172a", font=_font(17))
        d.text((600, ry + 16), f"{it['unit_price']:.2f}", fill="#0f172a", font=_font(17))
        d.text((735, ry + 16), f"{it['amount']:.2f}", fill="#0f172a", font=_font(17))
        ry += 54

    d.line([68, ry + 12, w - 48, ry + 12], fill="#cbd5e1", width=2)
    ty = ry + 42
    d.text((545, ty), "Subtotal:", fill="#475569", font=_font(18))
    d.text((710, ty), f"{inv['currency']} {inv['subtotal']:.2f}", fill="#0f172a", font=_font(18))
    d.text((545, ty + 38), "Tax (5%):", fill="#475569", font=_font(18))
    d.text((710, ty + 38), f"{inv['currency']} {inv['tax']:.2f}", fill="#0f172a", font=_font(18))
    d.rectangle([525, ty + 82, w - 48, ty + 134], fill="#1d4ed8")
    d.text((545, ty + 96), "TOTAL DUE:", fill="#ffffff", font=_font(19, bold=True))
    d.text((695, ty + 96), f"{inv['currency']} {inv['total']:.2f}", fill="#ffffff", font=_font(19, bold=True))

    d.text((68, h - 68), "Synthetic corporate B2B sample invoice for GenAI PR 2 accuracy benchmarking.", fill="#64748b", font=_font(14))
    img.save(out_path)


def main() -> None:
    new_invoices = [
        {
            "filename": "inv_04_northwind_saas.png",
            "source": "synthetic_template_minimal_saas",
            "vendor": "Northwind Cloud Sync",
            "invoice_number": "NW-2026-409",
            "date": "2026-12-03",
            "currency": "USD",
            "line_items": [
                {"description": "Team Seats Plan (5 Users)", "quantity": 5, "unit_price": 12.00, "amount": 60.00},
                {"description": "Automated Backup Add-on", "quantity": 1, "unit_price": 25.00, "amount": 25.00},
                {"description": "Webhook Delivery Tier", "quantity": 2, "unit_price": 7.50, "amount": 15.00},
            ],
            "subtotal": 100.00,
            "tax": 8.00,
            "total": 108.00,
        },
        {
            "filename": "inv_05_verdant_retail.png",
            "source": "synthetic_template_retail_gst",
            "vendor": "Verdant Office Supplies",
            "invoice_number": "VO-2026-712",
            "date": "2026-12-11",
            "currency": "INR",
            "line_items": [
                {"description": "A4 Recycled Copier Paper (Ream)", "quantity": 4, "unit_price": 320.00, "amount": 1280.00},
                {"description": "Whiteboard Marker Pack (10 pcs)", "quantity": 2, "unit_price": 210.00, "amount": 420.00},
                {"description": "USB-C Laptop Hub", "quantity": 1, "unit_price": 1300.00, "amount": 1300.00},
            ],
            "subtotal": 3000.00,
            "tax": 360.00,
            "total": 3360.00,
        },
        {
            "filename": "inv_06_apex_consulting.png",
            "source": "synthetic_template_corporate_b2b",
            "vendor": "Apex Data Advisors",
            "invoice_number": "AD-2026-955",
            "date": "2026-12-20",
            "currency": "USD",
            "line_items": [
                {"description": "Data Schema Review Workshop", "quantity": 4, "unit_price": 95.00, "amount": 380.00},
                {"description": "Pipeline Cost Audit", "quantity": 2, "unit_price": 110.00, "amount": 220.00},
            ],
            "subtotal": 600.00,
            "tax": 30.00,
            "total": 630.00,
        },
    ]

    render_minimal_saas(new_invoices[0], INVOICE_DIR / new_invoices[0]["filename"])
    render_retail_boxed(new_invoices[1], INVOICE_DIR / new_invoices[1]["filename"])
    render_corporate_b2b(new_invoices[2], INVOICE_DIR / new_invoices[2]["filename"])
    for inv in new_invoices:
        print(f"Created {INVOICE_DIR / inv['filename']}")

    existing = json.loads(GT_PATH.read_text(encoding="utf-8"))
    by_name = {r["filename"]: r for r in existing}
    for inv in new_invoices:
        by_name[inv["filename"]] = inv
    merged = sorted(by_name.values(), key=lambda r: r["filename"])
    GT_PATH.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {GT_PATH} -> {len(merged)} total invoices")


if __name__ == "__main__":
    main()
