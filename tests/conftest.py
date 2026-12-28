import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


LOG_FILE = Path(__file__).resolve().parent / ".test_logs" / "app.log"


@pytest.fixture(autouse=True)
def no_langfuse(monkeypatch):
    monkeypatch.setenv("LOG_FILE", str(LOG_FILE))
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "AZURE_CU_ENDPOINT", "AZURE_CU_KEY", "CONTENT_UNDERSTANDING_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OCR_ENGINE", "none")           # the tests never call a real OCR service


@pytest.fixture
def docx_path(tmp_path):
    import docx
    w = docx.Document()
    w.add_heading("Risk Factors", 1)
    w.add_paragraph("We depend on a few suppliers.")
    t = w.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text, t.cell(1, 0).text, t.cell(1, 1).text = "Supplier", "Share", "Acme", "40%"
    w.add_heading("Outlook", 1)
    w.add_paragraph("Growth of 12 percent is expected.")
    p = tmp_path / "report.docx"
    w.save(p)
    return p


@pytest.fixture
def xlsx_path(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales 2025"
    ws.append(["ACME sales report"])
    ws.append([])
    ws.append(["Region", "Product", "Revenue", "P/E"])
    for i in range(1, 31):
        ws.append([["East", "West", "North"][i % 3], f"P{i}", i * 1000.5, "NM" if i % 7 == 0 else 8.0 + i])
    ws.append(["Total", None, 999999, None])
    p = tmp_path / "sales.xlsx"
    wb.save(p)
    return p


def parse_sse(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
