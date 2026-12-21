"""Generate data/rag/corpus/price_list.pdf: a price list with tables and small print,
the kind of document parsers find hardest (columns, multi-line cells, footers).

    uv run python scripts/make_price_pdf.py
"""

from pathlib import Path

from fpdf import FPDF
from fpdf.fonts import FontFace

OUT = Path(__file__).resolve().parent.parent / "data/rag/corpus/price_list.pdf"

SERVICES = [
    ("Women's haircut", "60 min", "$35", "Wash, cut and styling included"),
    ("Men's haircut", "30 min", "$20", "Also the price of a children's haircut"),
    ("Hair coloring, short hair", "120 min", "$80", "Strand test 48 h before, free"),
    ("Hair coloring, medium hair", "150 min", "$100", "Final price confirmed at consultation"),
    ("Hair coloring, long hair", "180 min", "$120", "Final price confirmed at consultation"),
    ("Manicure", "45 min", "$25", "Gel polish lasts 2-3 weeks"),
    ("Keratin treatment", "150 min", "after consultation", "Deposit $20 when booking"),
]
ADD_ONS = [
    ("Gel polish removal (other salon)", "$5"),
    ("Nail art, per nail", "from $2"),
    ("Deep conditioning mask", "$10"),
    ("Evening or wedding hairstyle", "by arrangement"),
]
SMALL_PRINT = (
    "Prices are in US dollars and include all taxes. Payment by cash, Visa, Mastercard, "
    "Apple Pay or Google Pay. Cancellations less than 24 hours before the appointment are "
    "charged 50% of the service price; no-shows are charged in full. Every tenth visit is "
    "20% cheaper with the loyalty card; discounts do not combine. Students: 10% off "
    "haircuts Monday to Thursday before 2 pm. Prices valid from 1 December 2026."
)


def main() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Aurora Beauty Salon - Price List", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0, 6, "12 Khreshchatyk Street, Kyiv  |  +380 44 123 4567", new_x="LMARGIN", new_y="NEXT"
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Services", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    head = FontFace(emphasis="BOLD", fill_color=(230, 230, 240))
    with pdf.table(col_widths=(55, 22, 33, 80), headings_style=head) as table:
        table.row(("Service", "Duration", "Price", "Notes"))
        for row in SERVICES:
            table.row(row)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Add-ons", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    with pdf.table(col_widths=(120, 70), headings_style=head) as table:
        table.row(("Add-on", "Price"))
        for row in ADD_ONS:
            table.row(row)
    pdf.ln(6)

    pdf.set_font("Helvetica", "I", 7)
    pdf.multi_cell(0, 3.5, SMALL_PRINT)
    pdf.set_y(-20)
    pdf.set_font("Helvetica", "", 7)
    pdf.cell(0, 5, "Page 1 of 1  -  Aurora Beauty Salon  -  aurora-salon.example", align="C")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
