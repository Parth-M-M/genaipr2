"""Generate 3 synthetic fake invoice PNGs + 1 mock ticket + 1 sample chart for testing.

Usage:
    python scripts/generate_sample_invoices.py

No real personal data is used. All vendors, numbers, and totals are fictional.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
INVOICE_DIR = ROOT / "data" / "invoices"
VISION_DIR = ROOT / "data" / "vision_samples"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/seguisb.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def render_invoice(data: dict, out_path: Path) -> None:
    width, height = 900, 1080
    img = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(img)

    title_font = _load_font(34, bold=True)
    h2_font = _load_font(22, bold=True)
    body_font = _load_font(19, bold=False)
    bold_font = _load_font(19, bold=True)
    small_font = _load_font(15, bold=False)

    # Header bar
    draw.rectangle([0, 0, width, 125], fill="#1e293b")
    draw.text((48, 30), data["vendor"], fill="#ffffff", font=title_font)
    draw.text((48, 78), "SYNTHETIC TEST INVOICE  |  FICTIONAL DATA ONLY", fill="#94a3b8", font=small_font)
    draw.text((width - 235, 38), "INVOICE", fill="#38bdf8", font=title_font)

    # Metadata block
    y = 165
    draw.text((48, y), f"Invoice Number: {data['invoice_number']}", fill="#0f172a", font=bold_font)
    draw.text((48, y + 32), f"Invoice Date: {data['date']}", fill="#334155", font=body_font)
    draw.text((48, y + 64), f"Currency: {data['currency']}", fill="#334155", font=body_font)

    draw.text((540, y), "Bill To:", fill="#0f172a", font=bold_font)
    draw.text((540, y + 32), "Demo Student Sandbox", fill="#334155", font=body_font)
    draw.text((540, y + 64), "123 Example Road, Test City", fill="#334155", font=body_font)

    # Table header
    table_y = 305
    draw.rectangle([48, table_y, width - 48, table_y + 48], fill="#e2e8f0")
    draw.text((64, table_y + 13), "Description", fill="#0f172a", font=bold_font)
    draw.text((485, table_y + 13), "Qty", fill="#0f172a", font=bold_font)
    draw.text((575, table_y + 13), "Unit Price", fill="#0f172a", font=bold_font)
    draw.text((735, table_y + 13), "Amount", fill="#0f172a", font=bold_font)

    # Line items
    cur = data["currency"]
    row_y = table_y + 62
    for idx, item in enumerate(data["line_items"]):
        if idx % 2 == 1:
            draw.rectangle([48, row_y - 10, width - 48, row_y + 38], fill="#f8fafc")
        draw.text((64, row_y), item["description"], fill="#1e293b", font=body_font)
        draw.text((495, row_y), str(item["quantity"]), fill="#1e293b", font=body_font)
        draw.text((575, row_y), f"{item['unit_price']:.2f}", fill="#1e293b", font=body_font)
        draw.text((735, row_y), f"{item['amount']:.2f}", fill="#1e293b", font=body_font)
        row_y += 56

    draw.line([48, row_y + 12, width - 48, row_y + 12], fill="#cbd5e1", width=2)

    # Totals
    tot_y = row_y + 42
    draw.text((555, tot_y), "Subtotal:", fill="#334155", font=body_font)
    draw.text((725, tot_y), f"{cur} {data['subtotal']:.2f}", fill="#0f172a", font=body_font)
    draw.text((555, tot_y + 38), "Tax:", fill="#334155", font=body_font)
    draw.text((725, tot_y + 38), f"{cur} {data['tax']:.2f}", fill="#0f172a", font=body_font)

    draw.rectangle([535, tot_y + 82, width - 48, tot_y + 136], fill="#0f172a")
    draw.text((555, tot_y + 96), "TOTAL:", fill="#ffffff", font=h2_font)
    draw.text((690, tot_y + 96), f"{cur} {data['total']:.2f}", fill="#38bdf8", font=h2_font)

    if data.get("notes"):
        draw.rectangle([48, height - 150, width - 48, height - 95], fill="#fef3c7", outline="#f59e0b", width=2)
        draw.text((64, height - 134), "Note: Test invoice includes an intentional rounding/total check case.", fill="#92400e", font=small_font)

    draw.text((48, height - 60), "Generated locally for GenAI PR 2 testing. Not a valid tax invoice.", fill="#64748b", font=small_font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_mock_ticket(out_path: Path) -> None:
    img = Image.new("RGB", (760, 360), "#fffbeb")
    draw = ImageDraw.Draw(img)
    title_font = _load_font(28, bold=True)
    bold_font = _load_font(19, bold=True)
    body_font = _load_font(18)

    draw.rectangle([20, 20, 740, 340], outline="#d97706", width=3)
    draw.rectangle([20, 20, 740, 88], fill="#d97706")
    draw.text((45, 38), "RAILWAY E-TICKET (SAMPLE MOCK)", fill="#ffffff", font=title_font)

    draw.text((45, 118), "Train: 12952 Demo Express", fill="#1f2937", font=bold_font)
    draw.text((45, 156), "From: Surat (ST)", fill="#374151", font=body_font)
    draw.text((380, 156), "To: Ahmedabad (ADI)", fill="#374151", font=body_font)
    draw.text((45, 198), "Date: 29 Dec 2026", fill="#374151", font=body_font)
    draw.text((380, 198), "Departure: 07:45 AM", fill="#374151", font=body_font)
    draw.text((45, 240), "Coach / Seat: B2 / 34 (Window)", fill="#374151", font=body_font)
    draw.text((380, 240), "Fare: INR 425.00", fill="#1f2937", font=bold_font)
    draw.text((45, 290), "PNR: 000-0000000 (FICTIONAL SAMPLE)", fill="#92400e", font=body_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_sample_chart(out_path: Path) -> None:
    img = Image.new("RGB", (800, 480), "#ffffff")
    draw = ImageDraw.Draw(img)
    title_font = _load_font(24, bold=True)
    body_font = _load_font(17)
    small_font = _load_font(15)

    draw.text((55, 28), "Sample: Characters per Token by Script (Illustrative)", fill="#0f172a", font=title_font)
    bars = [
        ("English", 4.1, "#2563eb"),
        ("Code", 3.4, "#0d9488"),
        ("Hindi", 1.5, "#d97706"),
        ("Gujarati", 1.2, "#dc2626"),
        ("Emoji", 1.0, "#7c3aed"),
    ]
    base_y = 390
    max_val = 5.0
    draw.line([80, 90, 80, base_y], fill="#334155", width=2)
    draw.line([80, base_y, 750, base_y], fill="#334155", width=2)

    for i in range(6):
        y = base_y - int((i / max_val) * 280)
        draw.line([74, y, 80, y], fill="#334155", width=2)
        draw.text((46, y - 9), f"{i}.0", fill="#475569", font=small_font)

    x = 125
    for label, val, color in bars:
        bar_h = int((val / max_val) * 280)
        draw.rectangle([x, base_y - bar_h, x + 78, base_y], fill=color)
        draw.text((x + 20, base_y - bar_h - 28), f"{val:.1f}", fill="#0f172a", font=body_font)
        draw.text((x + 6, base_y + 14), label, fill="#1e293b", font=body_font)
        x += 122

    draw.text((55, 442), "Note: Replace with real tiktoken notebook chart after running Task 1.", fill="#64748b", font=small_font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    gt_path = INVOICE_DIR / "ground_truth.json"
    invoices = json.loads(gt_path.read_text(encoding="utf-8"))
    for inv in invoices:
        if inv.get("source", "").startswith("synthetic"):
            out_file = INVOICE_DIR / inv["filename"]
            render_invoice(inv, out_file)
            print(f"Created {out_file}")

    ticket_file = VISION_DIR / "sample_ticket.png"
    render_mock_ticket(ticket_file)
    print(f"Created {ticket_file}")

    chart_file = VISION_DIR / "sample_chart.png"
    render_sample_chart(chart_file)
    print(f"Created {chart_file}")


if __name__ == "__main__":
    main()
