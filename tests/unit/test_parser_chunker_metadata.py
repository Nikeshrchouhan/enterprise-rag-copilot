"""Unit tests for document parsing, structure-aware chunking, and RBAC metadata."""

from __future__ import annotations

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from fpdf import FPDF
import pymupdf
import pytest

from data_gen.generate_corpus import generate_corpus
from rag_copilot.ingestion.chunker import TextChunk, chunk_markdown
from rag_copilot.ingestion.metadata import resolve_metadata
from rag_copilot.ingestion.parser import DocumentParseError, parse_document


def _make_pdf_bytes_with_table() -> bytes:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.multi_cell(pdf.epw, 8, "INC-2026-999: Latency Audit", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", size=10)
    pdf.multi_cell(
        pdf.epw,
        5,
        "Pipeline recovery reduced P95 end-to-end latency across all stages.",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)
    with pdf.table(col_widths=(50, 40, 40), text_align="LEFT", line_height=5, padding=2) as table:
        for row_vals in [
            ["Stage", "P95 Before", "P95 After"],
            ["Dataflow Enrich", "18.4 min", "1.2 min"],
            ["BigQuery Merge", "21.5 min", "1.4 min"],
        ]:
            row = table.row()
            for val in row_vals:
                row.cell(val)
    return bytes(pdf.output())


def _make_blank_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def test_parse_document_rejects_empty_invalid_utf8_and_corrupt_pdf() -> None:
    with pytest.raises(DocumentParseError):
        parse_document("runbooks/empty.md", b"")

    with pytest.raises(DocumentParseError):
        parse_document("runbooks/whitespace.md", b"   \n\t  ")

    with pytest.raises(DocumentParseError):
        parse_document("policies/frontmatter_only.md", b"---\nallowed_roles: ['admin']\n---\n   ")

    with pytest.raises(DocumentParseError):
        parse_document("runbooks/bad_encoding.md", b"\xff\xfe\x00\x80")

    with pytest.raises(DocumentParseError):
        parse_document("incidents/corrupt.pdf", b"not-a-valid-pdf-stream")

    with pytest.raises(DocumentParseError):
        parse_document("incidents/blank.pdf", _make_blank_pdf_bytes())


def test_parse_document_extracts_markdown_table_from_real_fpdf2_pdf() -> None:
    pdf_bytes = _make_pdf_bytes_with_table()
    parsed = parse_document("incidents/INC-2026-999.pdf", pdf_bytes)

    assert "INC-2026-999" in parsed
    assert "|" in parsed
    assert "Stage" in parsed
    assert "P95 Before" in parsed
    assert "P95 After" in parsed
    assert "Dataflow Enrich" in parsed
    assert "18.4 min" in parsed
    assert "1.2 min" in parsed


def test_parse_document_annotates_dbt_yaml_with_model_headings() -> None:
    yml_bytes = (
        b"version: 2\n"
        b"models:\n"
        b"  - name: fct_orders_daily\n"
        b"    description: Daily order grain fact table.\n"
        b"  - name: dim_customers\n"
        b"    description: Customer dimension table.\n"
    )
    parsed = parse_document("catalog/dbt_models.yml", yml_bytes)

    assert "## Model: fct_orders_daily" in parsed
    assert "## Model: dim_customers" in parsed
    assert "Daily order grain fact table." in parsed


def test_parse_document_rejects_invalid_yaml() -> None:
    with pytest.raises(DocumentParseError):
        parse_document("catalog/broken.yml", b"models:\n  - name: [unclosed")


def test_parse_document_annotates_sql_with_model_and_cte_headings() -> None:
    sql_bytes = (
        b"-- Model: fct_refunds_net_mrr\n"
        b"-- Business Rule: Exclude status = 'fraud_cancelled'\n"
        b"WITH validated_refunds AS (\n"
        b"    SELECT refund_id, refund_amount_usd FROM raw_refunds\n"
        b")\n"
        b"SELECT refund_id, -1 * refund_amount_usd AS net_mrr_impact_usd\n"
        b"FROM validated_refunds\n"
    )
    parsed = parse_document("catalog/fct_refunds_net_mrr.sql", sql_bytes)

    assert "## Model: fct_refunds_net_mrr" in parsed or "# SQL Model: fct_refunds_net_mrr" in parsed
    assert "## CTE: validated_refunds" in parsed
    assert "fraud_cancelled" in parsed
    assert "SELECT refund_id" in parsed


def test_chunk_markdown_prepends_breadcrumb_and_respects_max_chars() -> None:
    md = "# BQ Runbook\n\n## Immediate Fix\n\n" + ("Check IAM roles. " * 120)
    chunks = chunk_markdown("runbooks/bq.md", md, max_chars=500, overlap_chars=80)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert isinstance(chunk, TextChunk)
        assert chunk.doc_id == "runbooks/bq.md"
        assert chunk.chunk_index == idx
        assert chunk.heading_path == "BQ Runbook > Immediate Fix"
        assert chunk.content.startswith(
            "[Source: runbooks/bq.md | Section: BQ Runbook > Immediate Fix]\n"
        )
        assert len(chunk.content) <= 500
        assert chunk.chunk_id == str(uuid5(NAMESPACE_URL, f"runbooks/bq.md::{idx}"))


def test_chunk_markdown_preserves_overlap_between_consecutive_chunks() -> None:
    sentences = [f"Sentence number {i:03d} explains step {i:03d} in detail." for i in range(40)]
    md = "# Operations\n\n## Recovery\n\n" + " ".join(sentences)
    chunks = chunk_markdown("runbooks/ops.md", md, max_chars=400, overlap_chars=100)

    assert len(chunks) >= 3
    prefix = "[Source: runbooks/ops.md | Section: Operations > Recovery]\n"
    body_0 = chunks[0].content.removeprefix(prefix)
    body_1 = chunks[1].content.removeprefix(prefix)

    # Tail of chunk 0 must overlap with head of chunk 1
    overlap_candidate = body_0[-40:]
    assert overlap_candidate in body_1


def test_chunk_markdown_tracks_heading_hierarchy_and_general_fallback() -> None:
    no_headings = "Plain paragraph without any markdown headers."
    plain_chunks = chunk_markdown("notes/plain.txt", no_headings)
    assert len(plain_chunks) == 1
    assert plain_chunks[0].heading_path == "General"
    assert plain_chunks[0].content.startswith("[Source: notes/plain.txt | Section: General]\n")

    nested = (
        "# Top\n"
        "Intro text.\n"
        "## Sub A\n"
        "### Detail A1\n"
        "Detail body.\n"
        "## Sub B\n"
        "Sub B body.\n"
    )
    chunks = chunk_markdown("docs/nested.md", nested, max_chars=1800, overlap_chars=240)
    paths = [c.heading_path for c in chunks]
    assert paths == ["Top", "Top > Sub A > Detail A1", "Top > Sub B"]


def test_chunk_markdown_ignores_headings_inside_fenced_code_and_strips_frontmatter() -> None:
    md = (
        "---\n"
        'allowed_roles: ["admin"]\n'
        "---\n"
        "# Security Policy\n\n"
        "## Verification\n\n"
        "Run the script:\n"
        "```bash\n"
        "# Not a markdown heading\n"
        "echo ok\n"
        "```\n"
    )
    chunks = chunk_markdown("policies/sec.md", md)
    assert len(chunks) == 1
    assert "allowed_roles" not in chunks[0].content
    assert chunks[0].heading_path == "Security Policy > Verification"
    assert "# Not a markdown heading" in chunks[0].content


def test_chunk_markdown_deterministic_chunk_ids_and_validation() -> None:
    md = "# Title\n\nParagraph one.\n\nParagraph two."
    first = chunk_markdown("doc.md", md, max_chars=1800, overlap_chars=240)
    second = chunk_markdown("doc.md", md, max_chars=1800, overlap_chars=240)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert first[0].chunk_id == str(uuid5(NAMESPACE_URL, "doc.md::0"))

    with pytest.raises(ValueError):
        chunk_markdown("doc.md", md, max_chars=0)
    with pytest.raises(ValueError):
        chunk_markdown("doc.md", md, max_chars=200, overlap_chars=200)


def test_resolve_metadata_assigns_rbac_roles_from_paths_and_frontmatter() -> None:
    exec_meta = resolve_metadata("policies/policy_executive_compensation_table_access.md", "")
    assert exec_meta == {
        "domain": "policy",
        "doc_type": "md",
        "allowed_roles": ["admin"],
    }

    pii_meta = resolve_metadata("policies/policy_pii_encryption_keys.md", "")
    assert pii_meta == {
        "domain": "policy",
        "doc_type": "md",
        "allowed_roles": ["data_engineer", "admin"],
    }

    inc_policy_meta = resolve_metadata("policies/policy_incident_escalation_secrets.md", "")
    assert inc_policy_meta["allowed_roles"] == ["data_engineer", "admin"]

    runbook_meta = resolve_metadata("runbooks/runbook_bq_403_permission.md", "")
    assert runbook_meta == {
        "domain": "runbook",
        "doc_type": "md",
        "allowed_roles": ["analyst", "data_engineer", "admin"],
    }

    catalog_meta = resolve_metadata("catalog/fct_orders_daily.sql", "")
    assert catalog_meta == {
        "domain": "catalog",
        "doc_type": "sql",
        "allowed_roles": ["analyst", "data_engineer", "admin"],
    }

    incident_pdf_meta = resolve_metadata("incidents/INC-2026-041_black_friday_latency.pdf", "")
    assert incident_pdf_meta == {
        "domain": "incident",
        "doc_type": "pdf",
        "allowed_roles": ["analyst", "data_engineer", "admin"],
    }

    # YAML frontmatter overrides default roles when present
    custom_md = "---\nallowed_roles:\n  - admin\n---\n# Custom Secret\nBody\n"
    custom_meta = resolve_metadata("policies/custom_rule.md", custom_md)
    assert custom_meta["allowed_roles"] == ["admin"]


def test_full_generated_corpus_parses_chunks_and_resolves_metadata(tmp_path: Path) -> None:
    files = generate_corpus(tmp_path)
    assert len(files) == 24

    for path in files:
        doc_id = path.relative_to(tmp_path).as_posix()
        raw = path.read_bytes()
        parsed = parse_document(doc_id, raw)
        assert parsed.strip()
        chunks = chunk_markdown(doc_id, parsed)
        assert len(chunks) >= 1
        meta = resolve_metadata(doc_id, parsed)
        assert meta["domain"] in {"catalog", "runbook", "incident", "policy"}
        assert meta["allowed_roles"]
