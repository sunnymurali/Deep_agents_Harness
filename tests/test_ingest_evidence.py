import pytest

from app.evidence import check_evidence, check_schema, schema_errors
from app.ingest import CHUNK_CHARS, ingest, recursive_split


def test_recursive_split_keeps_size_and_text():
    text = ("word " * 40 + "\n\n") * 30 + "z" * 9000
    parts = recursive_split(text, 1000)
    assert all(len(p) <= 1000 for p in parts)
    assert "".join(parts).replace("\n", "").replace(" ", "").count("z") == 9000


def test_docx_sections_and_tables(docx_path):
    d = ingest(docx_path)
    assert d.kind == "docx"
    assert any("Acme | 40%" in u.text for u in d.units)
    assert [u.label for u in d.units][0].startswith('section "Risk Factors"')


def test_xlsx_table_header_numbers_and_totals(xlsx_path):
    d = ingest(xlsx_path)
    t = d.tables["sales_2025"]
    assert d.table_info["sales_2025"]["header_row"] == 3
    assert d.table_info["sales_2025"]["total_rows"] == [34]
    assert t["Revenue"].dtype.kind == "f" and t["P/E"].dtype.kind == "f"
    assert t["P/E"].isna().sum() == 5                      # four NM placeholders plus the empty cell of the total row
    assert max(len(u.text) for u in d.units) <= CHUNK_CHARS + 100


def test_csv_decimal_comma_and_semicolons(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("Name;Amount\nA;1,5\nB;2,5\n", encoding="cp1252")
    assert ingest(p).tables["data"]["Amount"].tolist() == [1.5, 2.5]


def test_txt_chunks(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("\n".join(f"line {i} " + "word " * 12 for i in range(1, 200)), encoding="utf-8")
    d = ingest(p)
    assert len(d.units) > 3 and d.units[0].label.startswith("lines 1-")


@pytest.mark.parametrize("name,msg", [("a.png", "images"), ("a.doc", "old"), ("a.pptx", "unsupported")])
def test_unsupported(tmp_path, name, msg):
    p = tmp_path / name
    p.write_bytes(b"x")
    with pytest.raises(ValueError, match=msg):
        ingest(p)


def test_evidence_rules(docx_path):
    d = ingest(docx_path)
    uid = d.units[0].id
    good = [{"claim": "Acme share", "unit": uid, "quote": "Acme | 40%", "calculation": ""}]
    assert check_evidence("Acme supplies 40%", good, d) == []
    assert check_evidence("Acme supplies 40% and 77.7", good, d)                       # 77.7 has no evidence
    assert check_evidence("x", [{"claim": "c", "unit": uid, "quote": "not there", "calculation": ""}], d)
    assert check_evidence("x", [{"claim": "c", "unit": "u999", "quote": "a", "calculation": ""}], d)
    assert check_evidence("40%", good, d, read=set())                                  # never read
    assert check_evidence("NOT_FOUND", [], d) == []
    assert check_evidence("long summary with 1234 numbers", [], d, strict=False) == []  # summary mode: evidence is optional
    assert check_evidence("s", [{"claim": "c", "unit": uid, "quote": "invented", "calculation": ""}], d, strict=False)


def test_schema_helpers():
    schema = {"type": "object", "properties": {"n": {"type": "number"}}, "required": ["n"]}
    check_schema(schema)
    assert schema_errors({"n": 1}, schema) == []
    assert schema_errors({}, schema) and schema_errors({"n": "x"}, schema)
    with pytest.raises(ValueError):
        check_schema({"type": "nonsense"})
