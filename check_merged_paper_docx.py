from __future__ import annotations

from pathlib import Path

from docx import Document


DOCX = Path("paper/merged_xray_ai_paper.docx")


def main() -> None:
    document = Document(DOCX)
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    print(f"paragraphs={len(paragraphs)}")
    print(f"tables={len(document.tables)}")
    print(f"first_paragraph={paragraphs[0] if paragraphs else ''}")
    for idx, table in enumerate(document.tables, start=1):
        rows = len(table.rows)
        cols = len(table.columns)
        empty_cells = sum(1 for row in table.rows for cell in row.cells if not cell.text.strip())
        print(f"table_{idx}=rows:{rows},cols:{cols},empty_cells:{empty_cells}")


if __name__ == "__main__":
    main()
