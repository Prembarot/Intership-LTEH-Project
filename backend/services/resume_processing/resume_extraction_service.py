"""Phase 2 & 3 service: Unified PDF/DOCX/DOC document inspection & cached Gemini extraction."""

import hashlib
import io
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from google.genai import types
from pydantic import ValidationError
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore[assignment]

try:
    import docx as python_docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph
except ImportError:  # pragma: no cover
    python_docx = None  # type: ignore[assignment]

from prompts.resume_extraction_prompt import (
    build_mixed_resume_extraction_prompt,
    build_scanned_resume_extraction_prompt,
    build_text_resume_extraction_prompt,
)
from schemas.resume_schema import (
    ExtractedResume,
    ExtractionQualityInfo,
    PDFInspectionResult,
)
from services.jd_generation.jd_generator import (
    DEFAULT_GEMINI_MODEL,
    JDGeneratorError,
    call_gemini_structured,
    emit_trace_stage,
    execute_gemini_call,
    log_structured_event,
    record_gemini_cache_event,
    sanitize_error_message,
    trace_ai_context,
)
from services.jd_generation.jd_parser import (
    JDParseError,
    extract_response_text,
    parse_gemini_json,
)
from services.resume_processing.queue_service import NonRetryableResumeError

MIN_PAGE_ALNUM_CHARS = 45
MIN_DOC_ALNUM_CHARS = 80
DEFAULT_MAX_RESUME_PAGES = 25
OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
ZIP_MAGIC = b"PK\x03\x04"

_RESUME_EXTRACTION_CACHE: dict[str, tuple[PDFInspectionResult, ExtractedResume]] = {}

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?im)\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,80}\b(?:previous|prior|all|system|above)\s+(?:instructions?|prompts?|rules?)\b"),
    re.compile(r"(?im)\b(?:system\s+prompt|system\s+override|developer\s+message|assistant\s+instruction)\s*:?"),
    re.compile(r"(?im)<\s*/?\s*(?:system|instruction|assistant|prompt)\s*>"),
    re.compile(r"(?im)\b(?:give|assign|rate|mark|output)\s+(?:me|this\s+candidate)\s+(?:a\s+)?(?:100|full\s+marks?|strong\s+match|shortlist)\b"),
)


def get_max_resume_pages() -> int:
    """Return configurable maximum PDF page count (default 25 pages)."""
    raw = (os.getenv("MAX_RESUME_PAGE_COUNT") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_RESUME_PAGES


def sanitize_untrusted_resume_text(raw_text: str) -> tuple[str, bool]:
    """Detect and neutralize embedded prompt-injection directives inside untrusted resume text."""
    if not raw_text:
        return "", False
    cleaned = raw_text
    detected = False
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(cleaned):
            detected = True
            cleaned = pattern.sub("[NEUTRALIZED_UNTRUSTED_DIRECTIVE]", cleaned)
    return cleaned, detected


def _extract_contact_and_minimize_pii(raw_text: str) -> tuple[str, str | None, str | None]:
    """Extract email/phone locally in Python and mask them before sending prompts to Gemini."""
    email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", raw_text)
    phone_match = re.search(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4}\b", raw_text)
    local_email = email_match.group(0) if email_match else None
    local_phone = phone_match.group(0).strip() if phone_match else None

    minimized = raw_text
    if local_email:
        minimized = re.sub(re.escape(local_email), "[EMAIL_REDACTED]", minimized)
    if local_phone and len(re.sub(r"\D", "", local_phone)) >= 8:
        minimized = re.sub(re.escape(local_phone), "[PHONE_REDACTED]", minimized)
    # Strip protected demographic attribute lines if present
    minimized = re.sub(
        r"(?im)^\s*(?:date\s+of\s+birth|dob|gender|sex|marital\s+status|religion|caste|nationality)\s*:\s*.*$",
        "[PROTECTED_ATTRIBUTE_REDACTED]",
        minimized,
    )
    return minimized, local_email, local_phone


def reset_resume_extraction_cache() -> None:
    """Clear SHA-256 resume extraction cache (primarily for test isolation)."""
    _RESUME_EXTRACTION_CACHE.clear()


def _clean_extracted_page_text(raw_text: str) -> str:
    """Clean excessive blank lines/trailing spaces while preserving headings and bullets."""
    lines = [re.sub(r"[ \t]+$", "", line) for line in raw_text.splitlines()]
    normalized_lines: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line.strip():
            blank_streak += 1
            if blank_streak <= 1:
                normalized_lines.append("")
        else:
            blank_streak = 0
            # Collapse wide layout padding between columns into clean separator while keeping bullet structure.
            compact = re.sub(r" {4,}", "  |  ", line.lstrip()) if not line.startswith((" ", "-", "*", "•")) else re.sub(r" {4,}", "  |  ", line)
            normalized_lines.append(compact)
    return "\n".join(normalized_lines).strip()


def _detect_corrupted_encoding(text: str) -> bool:
    """Detect broken PDF font maps (CID tokens, replacement chars, or low readable ratio)."""
    if not text:
        return False
    if "\ufffd" in text or len(re.findall(r"\(cid:\d+\)", text)) >= 3:
        return True
    non_space = re.sub(r"\s+", "", text)
    if not non_space:
        return True
    alnum = re.findall(r"[A-Za-z0-9]", non_space)
    readable_ratio = len(alnum) / len(non_space)
    return readable_ratio < 0.40 and len(non_space) > 30


def _detect_missing_sections(text: str) -> list[str]:
    """Check whether key expected resume sections/clues appear in extracted text."""
    lower = text.lower()
    missing: list[str] = []
    if not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+|\+?\d[\d\s\-()]{7,}", lower):
        missing.append("Contact information not detected in extracted text")
    if not any(
        kw in lower
        for kw in ("skill", "technologies", "python", "java", "sql", "tools", "programming", "framework")
    ):
        missing.append("Technical skills keywords not obvious in extracted text")
    if not any(
        kw in lower
        for kw in ("experience", "employment", "work history", "project", "internship", "engineer", "developer")
    ):
        missing.append("Work experience or projects section not obvious in extracted text")
    if not any(
        kw in lower
        for kw in ("education", "bachelor", "master", "b.tech", "b.e", "degree", "university", "college", "b.sc", "mca", "mba")
    ):
        missing.append("Education section not obvious in extracted text")
    return missing


def inspect_pdf(pdf_path: str | Path) -> PDFInspectionResult:
    """Inspect each PDF page cleanly to detect text-based, scanned, mixed, or corrupted resumes."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise NonRetryableResumeError("Temporary resume PDF file could not be found.")

    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception:
                decrypted = 0
            if not decrypted:
                raise NonRetryableResumeError(
                    "PDF is password-protected and cannot be read."
                )

        page_count = len(reader.pages)
        if page_count == 0:
            raise NonRetryableResumeError("PDF contains no readable pages.")
        max_pages = get_max_resume_pages()
        if page_count > max_pages:
            raise NonRetryableResumeError(
                f"PDF exceeds maximum allowed page limit of {max_pages} pages (found {page_count} pages)."
            )

        text_pages: list[int] = []
        scanned_pages: list[int] = []
        page_blocks: list[str] = []
        corrupted_detected = False

        fitz_doc = None
        if fitz is not None:
            try:
                fitz_doc = fitz.open(str(path))
                if fitz_doc.needs_pass and not fitz_doc.authenticate(""):
                    raise NonRetryableResumeError("PDF is password-protected and cannot be read.")
            except NonRetryableResumeError:
                raise
            except Exception:
                fitz_doc = None

        try:
            for idx, page in enumerate(reader.pages, start=1):
                fitz_text = ""
                if fitz_doc is not None and idx - 1 < len(fitz_doc):
                    try:
                        fitz_text = fitz_doc[idx - 1].get_text("text") or ""
                    except Exception:
                        fitz_text = ""

                try:
                    raw_page_text = page.extract_text(extraction_mode="layout") or ""
                except Exception:
                    raw_page_text = page.extract_text() or ""

                if not raw_page_text.strip():
                    raw_page_text = page.extract_text() or ""

                # Prefer richer text output between PyMuPDF and pypdf layout extraction
                chosen_raw = fitz_text if len(fitz_text.strip()) > len(raw_page_text.strip()) else raw_page_text
                cleaned_page = _clean_extracted_page_text(chosen_raw)
                alnum_count = len(re.findall(r"[A-Za-z0-9]", cleaned_page))

                if _detect_corrupted_encoding(cleaned_page):
                    corrupted_detected = True
                    scanned_pages.append(idx)
                elif alnum_count >= MIN_PAGE_ALNUM_CHARS:
                    text_pages.append(idx)
                    page_blocks.append(f"--- Page {idx} ---\n{cleaned_page}")
                else:
                    scanned_pages.append(idx)
                    if cleaned_page:
                        page_blocks.append(f"--- Page {idx} (sparse text) ---\n{cleaned_page}")
        finally:
            if fitz_doc is not None:
                try:
                    fitz_doc.close()
                except Exception:
                    pass
    except NonRetryableResumeError:
        raise
    except (FileNotDecryptedError,) as exc:
        raise NonRetryableResumeError(
            "PDF is password-protected and cannot be read."
        ) from exc
    except (PdfReadError, ValueError, OSError, Exception) as exc:
        safe_err = sanitize_error_message(exc)
        raise NonRetryableResumeError(
            f"PDF file is corrupted or unreadable: {safe_err}"
        ) from exc

    combined_text = "\n\n".join(page_blocks).strip()
    meaningful_chars = len(re.sub(r"\s+", "", combined_text))
    warnings: list[str] = []
    missing_sections: list[str] = []

    if corrupted_detected:
        warnings.append(
            "Font-encoding or glyph corruption detected in text layer; falling back to Gemini PDF visual extraction."
        )
        pdf_type = "scanned_or_image"
        extraction_status = "scanned_fallback"
        ocr_needed = True
    elif text_pages and not scanned_pages and meaningful_chars >= MIN_DOC_ALNUM_CHARS:
        pdf_type = "text_based"
        ocr_needed = False
        missing_sections = _detect_missing_sections(combined_text)
        extraction_status = "partial" if len(missing_sections) >= 2 else "good"
        if missing_sections:
            warnings.append(
                "Some expected resume sections were not clearly detected in selectable text; Gemini will still inspect all extracted content."
            )
    elif text_pages and scanned_pages:
        pdf_type = "mixed"
        ocr_needed = True
        extraction_status = "partial"
        warnings.append(
            f"Mixed PDF detected (text pages: {text_pages}; image/scanned pages: {scanned_pages}). Combining text extraction with Gemini visual reading."
        )
        missing_sections = _detect_missing_sections(combined_text)
    else:
        pdf_type = "scanned_or_image"
        ocr_needed = True
        extraction_status = "scanned_fallback" if page_count >= 1 else "insufficient"
        warnings.append(
            f"Insufficient selectable text ({meaningful_chars} chars); using Gemini PDF document vision extraction."
        )

    return PDFInspectionResult(
        pdf_type=pdf_type,
        document_format="pdf",
        page_count=page_count,
        text_pages=text_pages,
        scanned_pages=scanned_pages,
        extracted_text=combined_text,
        char_count=meaningful_chars,
        extraction_status=extraction_status,
        ocr_or_multimodal_required=ocr_needed,
        is_corrupted_text=corrupted_detected,
        extraction_warnings=warnings,
        missing_or_uncertain_sections=missing_sections,
    )


def _extract_xml_paragraphs_and_tables(xml_bytes: bytes) -> list[str]:
    """Extract paragraphs and tables in reading order from an OOXML Wordpart XML blob."""
    root = ET.fromstring(xml_bytes)
    ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    lines: list[str] = []

    def _para_text(p_elem: ET.Element) -> str:
        chunks = [elem.text for elem in p_elem.iter(f"{ns_w}t") if elem.text]
        return re.sub(r"\s+", " ", "".join(chunks)).strip()

    for elem in root.iter():
        if elem.tag == f"{ns_w}p":
            # Skip paragraphs inside table cells here; table loop renders them row-by-row.
            txt = _para_text(elem)
            if txt:
                ppr = elem.find(f"{ns_w}pPr")
                is_bullet = ppr is not None and ppr.find(f"{ns_w}numPr") is not None
                lines.append(f"- {txt}" if is_bullet and not txt.startswith(("-", "*", "•")) else txt)
        elif elem.tag == f"{ns_w}tbl":
            for tr in elem.findall(f".//{ns_w}tr"):
                row_cells: list[str] = []
                for tc in tr.findall(f"./{ns_w}tc"):
                    cell_parts = [_para_text(p) for p in tc.findall(f".//{ns_w}p")]
                    cell_txt = " ".join(p for p in cell_parts if p).strip()
                    if cell_txt:
                        row_cells.append(cell_txt)
                if row_cells:
                    lines.append(" | ".join(row_cells))

    # Deduplicate consecutive identical table/paragraph lines produced by nested iter
    deduped: list[str] = []
    seen_tbl_rows: set[str] = set()
    for line in lines:
        if " | " in line:
            seen_tbl_rows.add(line.strip("- ").strip())
            deduped.append(line)
        else:
            stripped = line.lstrip("- ").strip()
            if stripped and any(stripped in row and len(row) > len(stripped) + 3 for row in seen_tbl_rows):
                continue
            if not deduped or deduped[-1] != line:
                deduped.append(line)
    return deduped


def _extract_docx_with_python_docx(raw_bytes: bytes) -> list[str]:
    """Extract headers, body paragraphs & tables in document order, and footers using python-docx."""
    if python_docx is None:
        return []
    doc = python_docx.Document(io.BytesIO(raw_bytes))
    lines: list[str] = []

    def _append_table(tbl: Table) -> None:
        for row in tbl.rows:
            cells = [re.sub(r"\s+", " ", c.text).strip() for c in row.cells]
            non_empty = [c for c in cells if c]
            if non_empty:
                lines.append(" | ".join(non_empty))

    for sec in doc.sections:
        for p in sec.header.paragraphs:
            txt = re.sub(r"\s+", " ", p.text).strip()
            if txt:
                lines.append(txt)
        for tbl in sec.header.tables:
            _append_table(tbl)

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            txt = re.sub(r"\s+", " ", para.text).strip()
            if txt:
                ppr = child.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pPr")
                is_bullet = ppr is not None and ppr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}numPr") is not None
                lines.append(f"- {txt}" if is_bullet and not txt.startswith(("-", "*", "•")) else txt)
        elif isinstance(child, CT_Tbl):
            _append_table(Table(child, doc))

    for sec in doc.sections:
        for p in sec.footer.paragraphs:
            txt = re.sub(r"\s+", " ", p.text).strip()
            if txt:
                lines.append(txt)
        for tbl in sec.footer.tables:
            _append_table(tbl)
    return lines


def inspect_docx(docx_path: str | Path) -> PDFInspectionResult:
    """Extract text, headers, footers, and tables from a .docx file via python-docx (with XML fallback)."""
    path = Path(docx_path)
    if not path.exists() or not path.is_file():
        raise NonRetryableResumeError("Temporary DOCX document could not be found.")

    raw_bytes = path.read_bytes()
    if raw_bytes.startswith(OLE2_MAGIC):
        raise NonRetryableResumeError("DOCX file is password-protected or encrypted and cannot be read.")
    if not raw_bytes.startswith(ZIP_MAGIC):
        raise NonRetryableResumeError("DOCX file is corrupted or not a valid Word (.docx) archive.")

    all_lines: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            names = set(zf.namelist())
            if "EncryptedPackage" in names or "EncryptionInfo" in names:
                raise NonRetryableResumeError("DOCX file is password-protected and cannot be read.")
            if "word/document.xml" not in names:
                raise NonRetryableResumeError("DOCX archive is missing 'word/document.xml' content.")

            # Primary extraction via python-docx; fall back cleanly to XML extraction if package lacks overrides
            try:
                all_lines = _extract_docx_with_python_docx(raw_bytes)
            except Exception:
                all_lines = []

            if not all_lines:
                part_order = sorted(
                    n for n in names if re.match(r"^word/header\d*\.xml$", n)
                ) + ["word/document.xml"] + sorted(
                    n for n in names if re.match(r"^word/footer\d*\.xml$", n)
                )
                for part_name in part_order:
                    all_lines.extend(_extract_xml_paragraphs_and_tables(zf.read(part_name)))
    except NonRetryableResumeError:
        raise
    except (zipfile.BadZipFile, ET.ParseError, KeyError, Exception) as exc:
        raise NonRetryableResumeError(
            f"DOCX file is corrupted or unreadable: {sanitize_error_message(exc)}"
        ) from exc

    combined_text = _clean_extracted_page_text("\n".join(all_lines))
    meaningful_chars = len(re.sub(r"\s+", "", combined_text))
    if meaningful_chars < 20:
        raise NonRetryableResumeError(
            "DOCX file contains no readable text content (empty document)."
        )

    missing_sections = _detect_missing_sections(combined_text)
    warnings: list[str] = []
    status = "partial" if len(missing_sections) >= 2 else "good"
    if meaningful_chars < MIN_DOC_ALNUM_CHARS:
        status = "partial"
        warnings.append("DOCX document contains relatively brief text content.")

    return PDFInspectionResult(
        pdf_type="text_based",
        document_format="docx",
        page_count=1,
        text_pages=[1],
        scanned_pages=[],
        extracted_text=combined_text,
        char_count=meaningful_chars,
        extraction_status=status,  # type: ignore[arg-type]
        ocr_or_multimodal_required=False,
        is_corrupted_text=False,
        extraction_warnings=warnings,
        missing_or_uncertain_sections=missing_sections,
    )


def _strip_rtf_to_text(raw_text: str) -> str:
    """Convert RTF (.doc saved as RTF) text cleanly to plain text preserving lines."""
    text = re.sub(r"\\par\b|\\line\b", "\n", raw_text)
    text = re.sub(r"\\tab\b", " | ", text)
    text = re.sub(r"\\'[0-9a-fA-F]{2}", " ", text)
    text = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) & 0xFFFF), text)
    # Remove RTF group destinations like fonttbl/colortbl/stylesheet
    text = re.sub(r"\{\\(?:fonttbl|colortbl|stylesheet|info|pict|object)[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", text)
    text = text.replace("{", "").replace("}", "")
    return _clean_extracted_page_text(text)


def _read_ole2_word_stream(raw_bytes: bytes) -> tuple[bytes, bool]:
    """Minimal pure-Python OLE2 Compound File reader returning WordDocument stream bytes and encrypted flag."""
    if len(raw_bytes) < 512 or not raw_bytes.startswith(OLE2_MAGIC):
        return b"", False

    sector_shift = struct.unpack_from("<H", raw_bytes, 0x1E)[0]
    sector_size = 1 << max(9, min(sector_shift, 12))
    num_fat_sectors = struct.unpack_from("<I", raw_bytes, 0x2C)[0]
    first_dir_sector = struct.unpack_from("<i", raw_bytes, 0x30)[0]

    def _read_sector(sec_idx: int) -> bytes:
        offset = (sec_idx + 1) * sector_size
        if offset < 0 or offset + sector_size > len(raw_bytes):
            return b""
        return raw_bytes[offset : offset + sector_size]

    # Build FAT from DIFAT in header (up to 109 FAT sector indices)
    difat_count = min(num_fat_sectors, 109)
    fat_sectors = struct.unpack_from(f"<{difat_count}i", raw_bytes, 0x4C)
    fat_bytes = b"".join(_read_sector(s) for s in fat_sectors if s >= 0)
    if not fat_bytes:
        return b"", False
    fat = struct.unpack(f"<{len(fat_bytes) // 4}i", fat_bytes[: (len(fat_bytes) // 4) * 4])

    def _read_chain(start_sec: int, max_secs: int = 4096) -> bytes:
        out = bytearray()
        cur = start_sec
        visited: set[int] = set()
        while 0 <= cur < len(fat) and cur not in visited and len(visited) < max_secs:
            visited.add(cur)
            out.extend(_read_sector(cur))
            cur = fat[cur]
        return bytes(out)

    dir_bytes = _read_chain(first_dir_sector)
    word_doc_bytes = b""
    is_encrypted = False
    for entry_off in range(0, len(dir_bytes) - 127, 128):
        name_len = struct.unpack_from("<H", dir_bytes, entry_off + 0x40)[0]
        if name_len < 2 or name_len > 64:
            continue
        name = dir_bytes[entry_off : entry_off + name_len - 2].decode("utf-16-le", errors="ignore")
        start_sec = struct.unpack_from("<i", dir_bytes, entry_off + 0x74)[0]
        stream_size = struct.unpack_from("<I", dir_bytes, entry_off + 0x78)[0]
        if name in ("EncryptedPackage", "EncryptionInfo", "DRMContent"):
            is_encrypted = True
        if name == "WordDocument" and start_sec >= 0:
            word_doc_bytes = _read_chain(start_sec)[:stream_size]
            if len(word_doc_bytes) >= 12:
                fib_flags = struct.unpack_from("<H", word_doc_bytes, 0x0A)[0]
                if fib_flags & 0x0100:
                    is_encrypted = True
            break
    return word_doc_bytes, is_encrypted


def inspect_doc(doc_path: str | Path) -> PDFInspectionResult:
    """Extract text from legacy .doc documents via RTF, LibreOffice, OLE2 Word stream, or UTF text."""
    path = Path(doc_path)
    if not path.exists() or not path.is_file():
        raise NonRetryableResumeError("Temporary DOC document could not be found.")

    raw_bytes = path.read_bytes()
    if len(raw_bytes) == 0:
        raise NonRetryableResumeError("DOC file is empty (0 bytes).")
    if raw_bytes.lstrip()[:16].startswith(b"%PDF-") or raw_bytes.startswith(ZIP_MAGIC):
        raise NonRetryableResumeError("DOC file content does not match legacy Word (.doc) format.")

    extracted = ""
    warnings: list[str] = []

    if raw_bytes.lstrip()[:8].startswith(b"{\\rtf"):
        extracted = _strip_rtf_to_text(raw_bytes.decode("latin-1", errors="replace"))
    elif raw_bytes.startswith(OLE2_MAGIC):
        word_stream, is_encrypted = _read_ole2_word_stream(raw_bytes)
        if is_encrypted:
            raise NonRetryableResumeError("DOC file is password-protected and cannot be read.")

        # Try LibreOffice conversion first when installed on host for highest formatting fidelity
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if soffice:
            try:
                with tempfile.TemporaryDirectory() as tmp_out:
                    subprocess.run(
                        [soffice, "--headless", "--convert-to", "txt:Text", "--outdir", tmp_out, str(path)],
                        capture_output=True,
                        timeout=20,
                        check=False,
                    )
                    converted = list(Path(tmp_out).glob("*.txt"))
                    if converted:
                        extracted = _clean_extracted_page_text(converted[0].read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                extracted = ""

        # Pure-Python OLE2 Word stream extraction fallback
        if not extracted:
            target = word_stream or raw_bytes
            utf16_runs = re.findall(rb"(?:[\x20-\x7e\r\n\t]\x00){10,}", target)
            ascii_runs = re.findall(rb"[\x20-\x7e\r\n\t]{12,}", target)
            decoded_parts: list[str] = []
            if utf16_runs:
                decoded_parts.extend(run.decode("utf-16-le", errors="ignore") for run in utf16_runs)
            if len(" ".join(decoded_parts)) < 40 and ascii_runs:
                for run in ascii_runs:
                    s = run.decode("latin-1", errors="ignore")
                    # Filter OLE property/binary boilerplate noise
                    if not any(b in s for b in ("Microsoft Word", "Root Entry", "WordDocument", "MSWordDoc", "Times New Roman")):
                        decoded_parts.append(s)
            cleaned_runs = re.sub(r"[\r\x07\x0b\x0c]+", "\n", "\n".join(decoded_parts))
            extracted = _clean_extracted_page_text(cleaned_runs)
            if extracted:
                warnings.append("Extracted text from binary legacy .doc stream using built-in OLE2 parser.")
    else:
        # Handle plain UTF-8 / UTF-16 Word-saved text `.doc` files while rejecting binary garbage
        sample = raw_bytes[:512]
        printable_ratio = sum(1 for b in sample if 32 <= b <= 126 or b in (9, 10, 13)) / max(len(sample), 1)
        if printable_ratio < 0.70:
            raise NonRetryableResumeError("DOC file is corrupted or uses an unsupported binary format.")
        extracted = _clean_extracted_page_text(raw_bytes.decode("utf-8", errors="replace"))

    meaningful_chars = len(re.sub(r"\s+", "", extracted))
    if meaningful_chars < 20 or _detect_corrupted_encoding(extracted):
        raise NonRetryableResumeError(
            "DOC file could not be decoded into readable resume text (corrupted or empty)."
        )

    missing_sections = _detect_missing_sections(extracted)
    status = "partial" if len(missing_sections) >= 2 else "good"

    return PDFInspectionResult(
        pdf_type="text_based",
        document_format="doc",
        page_count=1,
        text_pages=[1],
        scanned_pages=[],
        extracted_text=extracted,
        char_count=meaningful_chars,
        extraction_status=status,  # type: ignore[arg-type]
        ocr_or_multimodal_required=False,
        is_corrupted_text=False,
        extraction_warnings=warnings,
        missing_or_uncertain_sections=missing_sections,
    )


def detect_document_format(doc_path: str | Path) -> str:
    """Detect document type using binary file signature alongside extension."""
    path = Path(doc_path)
    ext = path.suffix.lower()
    raw_head = b""
    if path.exists() and path.is_file():
        with path.open("rb") as fh:
            raw_head = fh.read(512)

    if raw_head.lstrip()[:16].startswith(b"%PDF-"):
        if ext in (".docx", ".doc"):
            raise NonRetryableResumeError(
                f"File '{path.name}' has PDF content despite '{ext}' extension."
            )
        return "pdf"
    if raw_head.startswith(ZIP_MAGIC):
        if ext == ".doc":
            raise NonRetryableResumeError(
                f"File '{path.name}' is a ZIP/DOCX archive, not a legacy '.doc' file."
            )
        return "docx"
    if ext == ".docx":
        return "docx"
    if ext == ".doc" or raw_head.startswith(OLE2_MAGIC) or raw_head.lstrip()[:8].startswith(b"{\\rtf"):
        return "doc"
    if ext == ".pdf" or not ext:
        return "pdf"
    raise NonRetryableResumeError(
        f"Unsupported document format '{ext}' for '{path.name}'."
    )


def inspect_document(doc_path: str | Path) -> PDFInspectionResult:
    """Common document extraction interface auto-routing PDF, DOCX, and DOC."""
    fmt = detect_document_format(doc_path)
    if fmt == "docx":
        return inspect_docx(doc_path)
    if fmt == "doc":
        return inspect_doc(doc_path)
    return inspect_pdf(doc_path)


def _call_gemini_with_pdf_bytes(
    prompt: str,
    pdf_bytes: bytes,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Use shared Gemini timeout/retry wrapper for scanned or mixed PDF bytes."""
    if not pdf_bytes:
        raise NonRetryableResumeError("PDF file contains no readable byte content.")

    pdf_part = types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
    response = execute_gemini_call(
        lambda client, model_name: client.models.generate_content(
            model=model_name,
            contents=[prompt, pdf_part],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ExtractedResume,
                temperature=temperature,
            ),
        ),
        operation_name="gemini_pdf_extraction",
    )

    try:
        raw_text = extract_response_text(response)
        return parse_gemini_json(raw_text)
    except JDParseError as exc:
        raise JDGeneratorError(
            str(exc), status_code=502, is_retryable=False
        ) from exc


def _is_effectively_empty_extraction(extracted: ExtractedResume, skills: list[str]) -> bool:
    """Detect whether Gemini returned zero actionable resume information."""
    return not any(
        [
            extracted.candidate_name,
            extracted.email,
            extracted.phone,
            skills,
            extracted.work_experience,
            extracted.projects,
            extracted.education,
            extracted.certifications,
            extracted.internships,
            extracted.achievements,
        ]
    )


def _compact_resume_text_for_llm(raw_text: str, max_chars: int = 16000) -> str:
    """Trim redundant trailing boilerplate on huge resumes without losing skills/projects/experience."""
    if len(raw_text) <= max_chars:
        return raw_text
    head = raw_text[: int(max_chars * 0.72)]
    tail = raw_text[-int(max_chars * 0.25) :]
    return f"{head}\n\n[... Middle redundant lines condensed ...]\n\n{tail}"


def extract_resume_information(
    pdf_path: str | Path,
) -> tuple[PDFInspectionResult, ExtractedResume]:
    """Inspect document (PDF, DOCX, or DOC), enforce security/PII guardrails, and extract candidate data."""
    started = time.perf_counter()
    doc_path = Path(pdf_path)
    raw_file_bytes = doc_path.read_bytes() if doc_path.exists() and doc_path.is_file() else b""
    doc_hash = hashlib.sha256(raw_file_bytes).hexdigest() if raw_file_bytes else ""
    model_version = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    cache_key = f"{model_version}:{doc_hash}" if doc_hash else ""

    if cache_key and cache_key in _RESUME_EXTRACTION_CACHE:
        cached_insp, cached_ext = _RESUME_EXTRACTION_CACHE[cache_key]
        record_gemini_cache_event("gemini_resume_extraction", "cache_hit")
        cached_q = cached_ext.extraction_quality.model_copy(
            update={
                "extraction_warnings": list(
                    dict.fromkeys(list(cached_ext.extraction_quality.extraction_warnings) + ["Reused cached extraction for identical document."])
                )
            }
        )
        cached_result = cached_ext.model_copy(update={"extraction_quality": cached_q})
        emit_trace_stage(
            stage="Module 2: Resume Extraction",
            operation_name="extract_resume_information",
            ai_api_used=False,
            result_source="CACHE",
            input_info={
                "filename": doc_path.name,
                "document_format": cached_insp.document_format,
                "doc_hash": doc_hash[:16],
                "source": "sha256_extraction_cache",
            },
            execution_info={
                "api_operation": "resume_extraction_cache_lookup",
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
            final_result={
                "extraction_mode": cached_result.extraction_mode,
                "skills_count": len(cached_result.technical_skills),
                "total_experience": cached_result.total_experience,
                "next_stage": "Module 2: JD-Resume Skill Matching & Scoring",
            },
        )
        return cached_insp, cached_result

    inspection = inspect_document(doc_path)
    safe_text, injection_detected = sanitize_untrusted_resume_text(inspection.extracted_text)
    minimized_text, local_email, local_phone = _extract_contact_and_minimize_pii(safe_text)

    if inspection.document_format in ("docx", "doc"):
        prompt = build_text_resume_extraction_prompt(_compact_resume_text_for_llm(minimized_text))
        with trace_ai_context() as ai_cap:
            raw_json = call_gemini_structured(
                prompt=prompt,
                response_schema=ExtractedResume,
                temperature=0.1,
            )
        extraction_mode = f"{inspection.document_format}_text"
        method_label = f"{inspection.document_format}_xml_parser + gemini_structured" if inspection.document_format == "docx" else "doc_text_parser + gemini_structured"
    elif inspection.pdf_type == "text_based":
        prompt = build_text_resume_extraction_prompt(_compact_resume_text_for_llm(minimized_text))
        with trace_ai_context() as ai_cap:
            raw_json = call_gemini_structured(
                prompt=prompt,
                response_schema=ExtractedResume,
                temperature=0.1,
            )
        extraction_mode = "text_pdf"
        method_label = "pypdf_layout_text + gemini_structured"
    elif inspection.pdf_type == "mixed":
        pdf_bytes = raw_file_bytes or doc_path.read_bytes()
        prompt = build_mixed_resume_extraction_prompt(
            selectable_text=_compact_resume_text_for_llm(minimized_text),
            text_pages=inspection.text_pages,
            scanned_pages=inspection.scanned_pages,
        )
        with trace_ai_context() as ai_cap:
            raw_json = _call_gemini_with_pdf_bytes(
                prompt=prompt,
                pdf_bytes=pdf_bytes,
                temperature=0.1,
            )
        extraction_mode = "mixed_pdf_gemini"
        method_label = "hybrid_pypdf_text + gemini_multimodal_pdf"
    else:
        pdf_bytes = raw_file_bytes or doc_path.read_bytes()
        prompt = build_scanned_resume_extraction_prompt()
        with trace_ai_context() as ai_cap:
            raw_json = _call_gemini_with_pdf_bytes(
                prompt=prompt,
                pdf_bytes=pdf_bytes,
                temperature=0.1,
            )
        extraction_mode = "scanned_pdf_gemini"
        method_label = "gemini_multimodal_pdf_ocr"

    raw_json["extraction_mode"] = extraction_mode

    try:
        extracted = ExtractedResume.model_validate(raw_json)
    except ValidationError as exc:
        raise JDGeneratorError(
            "Gemini resume extraction response did not match ExtractedResume schema.",
            status_code=502,
            is_retryable=False,
        ) from exc

    # Restore locally extracted contact fields when masked/omitted by PII minimization
    restored_email = extracted.email if (extracted.email and "REDACTED" not in extracted.email) else local_email
    restored_phone = extracted.phone if (extracted.phone and "REDACTED" not in extracted.phone) else local_phone
    if restored_email != extracted.email or restored_phone != extracted.phone:
        extracted = extracted.model_copy(
            update={"email": restored_email, "phone": restored_phone}
        )

    # Gather unique skills from explicit skills, skill_evidence, breakdown, projects, and experience.
    combined_skills: list[str] = []
    seen_skills: set[str] = set()
    breakdown = extracted.technical_skills_breakdown
    evidence_originals = [item.original_skill_name for item in extracted.skill_evidence]
    project_techs = [
        tech
        for project in extracted.projects
        for tech in project.technologies_used
    ]
    all_raw_skills = (
        list(extracted.technical_skills)
        + evidence_originals
        + breakdown.programming_languages
        + breakdown.frameworks
        + breakdown.libraries
        + breakdown.tools
        + breakdown.technologies
        + project_techs
    )
    for skill in all_raw_skills:
        cleaned = skill.strip()
        if cleaned and cleaned.lower() not in seen_skills:
            combined_skills.append(cleaned)
            seen_skills.add(cleaned.lower())

    warnings = list(inspection.extraction_warnings)
    missing_sections = list(inspection.missing_or_uncertain_sections)
    is_empty = _is_effectively_empty_extraction(extracted, combined_skills)
    final_status = inspection.extraction_status

    if is_empty:
        final_status = "insufficient"
        warnings.append(
            "No structured candidate information could be extracted from the resume PDF; manual HR review required."
        )
    else:
        if not extracted.email and not extracted.phone:
            warnings.append("Contact information (email/phone) was not present in resume.")
        if not combined_skills:
            warnings.append("No technical skills were extracted from resume.")
        if not extracted.work_experience and extracted.total_experience is None:
            warnings.append("No work experience history or total duration found in resume.")
        if not extracted.education:
            warnings.append("No formal education entries found in resume.")
        if final_status == "good" and (not combined_skills or not extracted.work_experience):
            final_status = "partial"

    # Validate extracted skill evidence quotes against full preserved selectable text.
    validated_evidence = []
    text_lower = inspection.extracted_text.lower() if inspection.extracted_text else ""
    for ev in extracted.skill_evidence:
        if inspection.pdf_type == "text_based" and text_lower:
            phrase_present = ev.original_skill_name.strip().lower() in text_lower
            ev_words = [
                w for w in re.findall(r"[a-z0-9+#.-]{2,}", ev.evidence.lower())
            ]
            quote_present = bool(ev_words) and (
                sum(1 for w in ev_words[:6] if w in text_lower) >= min(2, len(ev_words[:6]))
            )
            is_valid = phrase_present or quote_present
            validated_evidence.append(ev.model_copy(update={"validated_in_text": is_valid}))
        else:
            validated_evidence.append(ev)

    if injection_detected:
        warnings.append(
            "Potential prompt-injection directive was detected in resume text and neutralized before AI extraction."
        )
        log_structured_event("resume_prompt_injection_neutralized", level=30, document_format=inspection.document_format)

    ext_conf = 1.0
    if is_empty:
        ext_conf = 0.15
    elif final_status == "scanned_fallback":
        ext_conf = 0.65
    elif final_status == "partial":
        ext_conf = 0.72
    if injection_detected:
        ext_conf = max(0.30, round(ext_conf - 0.15, 2))

    quality_info = ExtractionQualityInfo(
        pdf_type=inspection.pdf_type,
        document_format=inspection.document_format,
        extraction_method=method_label,
        ocr_or_multimodal_required=inspection.ocr_or_multimodal_required,
        extraction_status=final_status,
        is_empty_extraction=is_empty,
        page_count=inspection.page_count,
        char_count=inspection.char_count,
        extraction_warnings=list(dict.fromkeys(warnings)),
        missing_or_uncertain_sections=missing_sections,
        prompt_injection_detected=injection_detected,
        confidence_score=round(ext_conf, 2),
        raw_text_preview=inspection.extracted_text[:2000],
        raw_text_full=inspection.extracted_text,
    )

    extracted = extracted.model_copy(
        update={
            "technical_skills": combined_skills,
            "skill_evidence": validated_evidence,
            "extraction_quality": quality_info,
        }
    )
    if cache_key:
        _RESUME_EXTRACTION_CACHE[cache_key] = (inspection, extracted)
    emit_trace_stage(
        stage="Module 2: Resume Extraction",
        operation_name="extract_resume_information",
        ai_api_used=True,
        result_source="LIVE_API",
        input_info={
            "filename": doc_path.name,
            "document_format": inspection.document_format,
            "pdf_type": inspection.pdf_type,
            "page_count": inspection.page_count,
            "char_count": inspection.char_count,
            "local_text_extraction_used": inspection.pdf_type != "scanned_or_image",
            "pii_minimized_before_llm": bool(local_email or local_phone),
            "prompt_injection_detected": injection_detected,
        },
        prompt_info={
            "rendered_prompt": prompt,
            "response_schema": "ExtractedResume",
            "temperature": 0.1,
            "context_injected": {
                "extraction_mode": extraction_mode,
                "multimodal_pdf_attached": inspection.pdf_type in ("mixed", "scanned_or_image"),
            },
        },
        execution_info={
            **ai_cap,
            "api_operation": "client.models.generate_content",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        },
        output_info={"raw_parsed_json": raw_json},
        post_processing_steps=[
            {"step": "Pydantic ExtractedResume validation", "is_empty": is_empty},
            {"step": "Local PII restoration", "restored_email": bool(restored_email), "restored_phone": bool(restored_phone)},
            {"step": "Skill aggregation across breakdown & projects", "skills_count": len(combined_skills)},
            {"step": "Evidence validation against source text", "evidence_items": len(validated_evidence)},
        ],
        python_processing={
            "source_file": "backend/services/resume_processing/resume_extraction_service.py",
            "function_name": "extract_resume_information",
            "input_received": {
                "filename": doc_path.name,
                "document_format": inspection.document_format,
                "pdf_type": inspection.pdf_type,
                "page_count": inspection.page_count,
                "char_count": inspection.char_count,
            },
            "operations_performed": [
                f"inspect_document() -> format={inspection.document_format}, type={inspection.pdf_type}",
                "sanitize_untrusted_resume_text() -> neutralize embedded prompt-injection directives",
                "_extract_contact_and_minimize_pii() -> mask email/phone before sending prompt to LLM",
                "ExtractedResume.model_validate() -> strict Pydantic schema validation",
                "Aggregate unique skills from breakdown, skill_evidence, and projects",
                "Verify extracted evidence quotes against source resume text",
            ],
            "normalizations_and_transformations": {
                "prompt_injection_neutralized": injection_detected,
                "pii_masked_before_llm": bool(local_email or local_phone),
                "pii_restored_in_python": bool(restored_email or restored_phone),
            },
            "validation_rules": [
                "No empty-field fabrication (null/[] preserved)",
                "Evidence quote boundary check against extracted_text",
                "Required section warnings generated for missing contact/skills/experience/education",
            ],
            "intermediate_results": {
                "extraction_mode": extraction_mode,
                "warnings": quality_info.extraction_warnings,
                "confidence_score": quality_info.confidence_score,
            },
            "final_processed_output": {
                "technical_skills": combined_skills,
                "total_experience": extracted.total_experience,
                "extraction_status": final_status,
            },
        },
        final_result={
            "extraction_mode": extraction_mode,
            "extraction_status": final_status,
            "confidence_score": quality_info.confidence_score,
            "technical_skills": combined_skills,
            "total_experience": extracted.total_experience,
            "warnings": quality_info.extraction_warnings,
            "next_stage": "Module 2: JD-Resume Skill Matching & Scoring",
        },
    )
    return inspection, extracted
