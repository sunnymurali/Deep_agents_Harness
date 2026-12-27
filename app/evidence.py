"""EVIDENCE CHECK (code, not a model): every fact in an answer must come with an exact quote from a unit.
Plus the schema check used by the structured mode."""
import json
import re
import unicodedata


def norm(s):
    s = unicodedata.normalize("NFKC", s).replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def _nums(s):
    """Numbers in a text, in one canonical form. Whole numbers below 10 are ignored (list numbers, 'Q2', 'three customers')."""
    out = set()
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", s or ""):
        x = m.replace(",", "")
        try:
            v = float(x)
        except ValueError:
            continue
        if "." not in x and v < 10:
            continue
        out.add(("%.6f" % v).rstrip("0").rstrip("."))
    return out


def check_evidence(answer, evidence, doc, read=None, sql_outputs=(), strict=True):
    """Return a list of problems (empty = fine).
    read: unit ids the agent actually read (None = do not check).
    sql_outputs: texts returned by run_sql, which evidence with unit 'sql' must quote.
    strict=True: every fact needs evidence and every number in the answer must be backed (answers to questions, structured results).
    strict=False: evidence is optional (verbose summaries); the items that are given must still be exact quotes."""
    if answer.strip().upper() == "NOT_FOUND":
        return []
    if not evidence:
        return ["No evidence given. Give one evidence item for every fact, number and date in the answer."] if strict else []
    errors, supported = [], set()
    for e in evidence:
        uid, quote, claim = str(e.get("unit", "")).strip(), e.get("quote", "") or "", e.get("claim", "")
        ok = False
        if uid.lower() == "sql":
            ok = bool(norm(quote)) and any(norm(quote) in norm(o) for o in sql_outputs)
            if not ok:
                errors.append(f"The quote for '{claim}' is not in any run_sql result.")
        elif uid not in doc.index:
            errors.append(f"Unit '{uid}' (claim '{claim}') does not exist.")
        elif read is not None and uid not in read:
            errors.append(f"Unit {uid} (claim '{claim}') was never read with read_unit; read it first.")
        elif not norm(quote) or norm(quote) not in norm(doc.index[uid].text):
            errors.append(f"The quote for '{claim}' is not in unit {uid}. Quote the text exactly.")
        else:
            ok = True
        if ok:
            supported |= _nums(quote) | _nums(e.get("calculation", ""))
    if strict:
        missing = _nums(answer) - supported
        if missing:
            errors.append(f"No evidence for these numbers in the answer: {sorted(missing)}. Add an evidence item whose quote contains each one "
                          "(or whose calculation shows how it was derived), or leave the number out.")
    return errors


def schema_errors(result, schema, limit=8):
    """Problems of `result` against a JSON Schema, as short readable strings (empty = valid)."""
    from jsonschema import Draft202012Validator
    errs = []
    for e in sorted(Draft202012Validator(schema).iter_errors(result), key=lambda e: list(map(str, e.absolute_path))):
        where = "/".join(str(p) for p in e.absolute_path) or "(root)"
        errs.append(f"{where}: {e.message[:160]}")
    return errs[:limit]


def check_schema(schema):
    """Raise ValueError if `schema` is not a valid JSON Schema."""
    from jsonschema import Draft202012Validator
    from jsonschema.exceptions import SchemaError
    if not isinstance(schema, dict):
        raise ValueError("schema must be a JSON object")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as e:
        raise ValueError(f"invalid JSON Schema: {e.message[:200]}")


def as_text(result) -> str:
    return json.dumps(result, ensure_ascii=False)
