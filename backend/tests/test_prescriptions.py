"""Async API and unit tests for No-Tesseract Hybrid Prescription OCR.

All TrOCR model inference and Groq API calls are mocked so automated tests
never download Hugging Face model weights or call external services.
"""

import io
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from PIL import Image, ImageDraw

from app.config import settings
from app.database import (
    _manager,
    close_mongodb_connection,
    connect_to_mongodb,
    get_collection,
)
from app.main import app
from app.services.ocr_service import (
    classify_line_style,
    parse_prescription_text,
    preprocess_image,
    redact_pii_for_llm,
    segment_text_lines,
)
from tests.supabase_test_helpers import (
    create_supabase_user_and_headers,
    mock_supabase_jwt_env,
)

TEST_DATABASE_NAME = "meditrack_ai_test"


@pytest_asyncio.fixture
async def client(tmp_path: Path) -> AsyncIterator[AsyncClient]:
    """Yield an AsyncClient using an isolated test DB and temporary upload dir."""
    original_db_name = settings.DATABASE_NAME
    original_upload_dir = settings.UPLOAD_DIR
    original_max_mb = settings.MAX_UPLOAD_SIZE_MB
    original_groq_enabled = settings.OCR_GROQ_STRUCTURING_ENABLED
    original_groq_key = settings.GROQ_API_KEY

    settings.DATABASE_NAME = TEST_DATABASE_NAME
    settings.UPLOAD_DIR = str(tmp_path / "uploads")
    settings.MAX_UPLOAD_SIZE_MB = 1
    settings.OCR_GROQ_STRUCTURING_ENABLED = False

    await close_mongodb_connection()
    connected = await connect_to_mongodb()
    assert connected, "Local MongoDB must be running to execute prescription tests."

    await get_collection("users").delete_many({})
    await get_collection("family_profiles").delete_many({})
    await get_collection("medicines").delete_many({})
    await get_collection("prescriptions").delete_many({})

    transport = ASGITransport(app=app)
    try:
        with mock_supabase_jwt_env():
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                yield ac
    finally:
        if _manager.client is not None:
            await _manager.client.drop_database(TEST_DATABASE_NAME)
        await close_mongodb_connection()
        settings.DATABASE_NAME = original_db_name
        settings.UPLOAD_DIR = original_upload_dir
        settings.MAX_UPLOAD_SIZE_MB = original_max_mb
        settings.OCR_GROQ_STRUCTURING_ENABLED = original_groq_enabled
        settings.GROQ_API_KEY = original_groq_key


async def _register_and_login(
    client: AsyncClient,
    full_name: str,
    email: str,
) -> tuple[dict[str, str], dict[str, str]]:
    return await create_supabase_user_and_headers(client, full_name, email)


def _make_synthetic_pdf(pages: list[str]) -> bytes:
    """Create a synthetic in-memory PDF with one or more text pages."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_scanned_pdf_with_drawn_lines() -> bytes:
    """Create a PDF whose page contains an embedded raster image and zero native text."""
    png_bytes = _make_multiline_prescription_png()
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(36, 36, 540, 320), stream=png_bytes)
    pdf_bytes = doc.tobytes(deflate=True)
    doc.close()
    return pdf_bytes


def _make_synthetic_png() -> bytes:
    """Create a minimal clean image with minimal dark block."""
    img = Image.new("RGB", (600, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 60, 520, 95], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_multiline_prescription_png() -> bytes:
    """Create a synthetic multi-line image that yields 3 distinct line segments."""
    img = Image.new("RGB", (900, 420), color="white")
    draw = ImageDraw.Draw(img)
    # Draw 3 distinct separated horizontal text-like bands (printed-like + dense handwritten-like)
    for idx, (y_top, h, step) in enumerate([(45, 24, 18), (160, 26, 20), (280, 74, 4)]):
        for x in range(60, 760, step):
            draw.rectangle([x, y_top, x + max(6, step - 7), y_top + h], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_unauthenticated_prescription_requests_rejected(
    client: AsyncClient,
) -> None:
    fake_id = "507f1f77bcf86cd799439011"
    pdf_bytes = _make_synthetic_pdf(["Sample text"])
    assert (
        await client.post(
            "/prescriptions/upload",
            files={"file": ("rx.pdf", pdf_bytes, "application/pdf")},
        )
    ).status_code == 401
    assert (await client.get("/prescriptions")).status_code == 401
    assert (await client.get(f"/prescriptions/{fake_id}")).status_code == 401
    assert (await client.get(f"/prescriptions/{fake_id}/document")).status_code == 401
    assert (await client.post(f"/prescriptions/{fake_id}/process")).status_code == 401
    assert (
        await client.put(
            f"/prescriptions/{fake_id}/review",
            json={"medicines": [{"name": "Test"}]},
        )
    ).status_code == 401
    assert (
        await client.post(
            f"/prescriptions/{fake_id}/confirm",
            json={"add_to_medicines": False},
        )
    ).status_code == 401
    assert (await client.delete(f"/prescriptions/{fake_id}")).status_code == 401


@pytest.mark.asyncio
async def test_valid_multipage_pdf_bypasses_trocr_and_enforces_review_confirm(
    client: AsyncClient,
) -> None:
    user, headers = await _register_and_login(
        client,
        full_name="Patient One",
        email="rx_one@example.com",
    )

    pdf_bytes = _make_synthetic_pdf(
        [
            "Date: 2026-12-01\nDr. Synthetic Tester\nRx: SampleMed 500 mg oral twice daily for 7 days",
            "Page 2 notes: Follow up with pharmacist to confirm instructions.",
        ]
    )

    # TrOCR MUST NOT be invoked for native digital PDFs
    with patch("app.services.ocr_service._infer_line_with_trocr") as mock_trocr:
        upload_resp = await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("../unsafe_path/rx.pdf", pdf_bytes, "application/pdf")},
        )
        assert mock_trocr.call_count == 0

    assert upload_resp.status_code == 201
    rx = upload_resp.json()
    rx_id = rx["id"]
    assert rx["owner_user_id"] == user["id"]
    assert rx["original_filename"] == "rx.pdf"
    assert rx["page_count"] == 2
    assert [p["method"] for p in rx["ocr_pages"]] == ["pdf_text", "pdf_text"]
    assert rx["processing_status"] == "needs_review"
    assert rx["verification_status"] == "needs_review"
    assert "SampleMed" in rx["ocr_text"]
    assert "Page 2" in rx["ocr_text"]
    assert "storage_filename" not in rx
    assert "storage_path" not in rx

    orig = rx["original_extraction"]
    assert orig["requires_manual_review"] is True
    assert orig["prescribing_doctor"]["value"] == "Dr. Synthetic Tester"
    assert len(orig["medicines"]) == 1
    assert orig["medicines"][0]["medicine_name"]["value"] == "SampleMed"

    # Must NOT auto-add medicine before confirmation
    assert (await client.get("/medicines", headers=headers)).json() == []

    # Confirmation before review fails (400)
    assert (
        await client.post(
            f"/prescriptions/{rx_id}/confirm",
            headers=headers,
            json={"add_to_medicines": False},
        )
    ).status_code == 400

    # User reviews and saves corrections (original_extraction remains intact)
    review_resp = await client.put(
        f"/prescriptions/{rx_id}/review",
        headers=headers,
        json={
            "prescription_date": "2026-12-01",
            "prescribing_doctor": "Dr. Synthetic Tester",
            "medicines": [
                {
                    "name": "SampleMed",
                    "strength": "500 mg",
                    "dosage_instructions": "Take orally as instructed",
                    "frequency": "Twice daily",
                    "duration": "7 days",
                    "route_of_administration": "oral",
                }
            ],
            "notes": "Verified by user",
        },
    )
    assert review_resp.status_code == 200
    assert review_resp.json()["verification_status"] == "reviewed"

    # Adding to medicines without disclaimer acknowledgment is blocked (400)
    assert (
        await client.post(
            f"/prescriptions/{rx_id}/confirm",
            headers=headers,
            json={"add_to_medicines": True, "acknowledged_safety_disclaimer": False},
        )
    ).status_code == 400

    # Explicit confirmation creates medicine record
    confirm_resp = await client.post(
        f"/prescriptions/{rx_id}/confirm",
        headers=headers,
        json={"add_to_medicines": True, "acknowledged_safety_disclaimer": True},
    )
    assert confirm_resp.status_code == 200
    confirmed = confirm_resp.json()
    assert confirmed["processing_status"] == "confirmed"
    assert confirmed["verification_status"] == "confirmed"
    assert len(confirmed["created_medicine_ids"]) == 1

    meds_after = await client.get("/medicines", headers=headers)
    assert len(meds_after.json()) == 1
    assert meds_after.json()[0]["data_source"] == "prescription_extracted"

    dl_resp = await client.get(f"/prescriptions/{rx_id}/document", headers=headers)
    assert dl_resp.status_code == 200
    assert dl_resp.content.startswith(b"%PDF-")


def test_line_segmentation_and_pii_redaction() -> None:
    """Verify multi-line segmentation, style routing, safe parsing, and strict PII stripping."""
    with Image.open(io.BytesIO(_make_multiline_prescription_png())) as img:
        pre = preprocess_image(img)
        crops, truncated = segment_text_lines(pre)
    assert len(crops) == 3
    assert truncated is False
    assert [classify_line_style(c) for c in crops] == ["printed", "printed", "handwritten"]

    raw = (
        "Patient Name: Asha Rao\n"
        "Phone: +91 98765 43210\n"
        "Email: asha@example.com\n"
        "Address: 42 MG Road, Bengaluru\n"
        "Dr. Kavita Nair\n"
        "Rx: Metformin 500 mg twice daily for 30 days\n"
        "Call 9123456789 for clinic desk"
    )
    redacted = redact_pii_for_llm(raw)
    assert "Asha Rao" not in redacted
    assert "98765" not in redacted
    assert "asha@example.com" not in redacted
    assert "42 MG Road" not in redacted
    assert "9123456789" not in redacted
    assert "Metformin 500 mg" in redacted
    assert "Dr. Kavita Nair" in redacted

    parsed = parse_prescription_text(
        "Medicine: Paracetamol 500 mg\n"
        "TAB AZITHROMYCIN 500MG once daily for 3 days\n"
        "Rx. Amoxicillin ! 250 mg twice daily for 5 days\n"
        "PARACTAMOL SOO WG",
        overall_confidence=0.58,
        from_uncalibrated_ocr=True,
    )
    assert [m.medicine_name.value for m in parsed.medicines] == [
        "Paracetamol",
        "AZITHROMYCIN",
        "Amoxicillin",
    ]
    assert parsed.medicines[0].dosage_instructions.value is None
    assert parsed.medicines[0].frequency.value is None
    assert all(m.medicine_name.review_status == "needs_review" for m in parsed.medicines)

    # Multi-line prescription blocks (separate dosage / regimen 1-0-1 / x 5 days / Adv:)
    multiline_parsed = parse_prescription_text(
        "THE WHITE TUSK\n"
        "***\n"
        "1 000 000 000\n"
        "Tab. Augmentini 625my\n"
        "1-0-1\n"
        "x3days\n"
        "Tab. Ena-flam\n"
        "1 - 0 - 1\n"
        "x 5 days\n"
        "Adv : Hexigel gum paint\n"
        "MASSAGE\n"
        "x1week\n"
        "C. EVID MORY\n"
        "400mg\n"
        "0-10\n"
        "X 3 MONTH\n"
        "\" I Tab. Augmentin' 625mg .\n"
        "Q) T-OPLOX -02\n"
        "3) T. PANTBP-QOR",
        overall_confidence=0.56,
        from_uncalibrated_ocr=True,
    )
    assert [m.medicine_name.value for m in multiline_parsed.medicines] == [
        "Augmentini 625my",
        "Ena-flam",
        "Hexigel gum paint",
        "EVID MORY",
        "Augmentin",
        "OPLOX -02",
        "PANTBP-QOR",
    ]
    assert multiline_parsed.medicines[4].strength.value == "625mg"
    assert multiline_parsed.medicines[5].medicine_name.value == "OPLOX -02"
    assert multiline_parsed.medicines[0].frequency_pattern.value == "1-0-1"
    assert multiline_parsed.medicines[0].frequency.value == "Twice daily (Morning and evening)"
    assert multiline_parsed.medicines[0].duration.value == "3 days"
    assert multiline_parsed.medicines[0].duration.source_text == "x3days"
    assert multiline_parsed.medicines[1].strength.value is None
    assert multiline_parsed.medicines[1].frequency_pattern.value == "1-0-1"
    assert multiline_parsed.medicines[1].frequency.value == "Twice daily (Morning and evening)"
    assert multiline_parsed.medicines[1].duration.value == "5 days"
    assert multiline_parsed.medicines[1].duration.source_text == "x 5 days"
    assert multiline_parsed.medicines[2].dosage_instructions.value and "MASSAGE" in multiline_parsed.medicines[2].dosage_instructions.value
    assert multiline_parsed.medicines[2].duration.value == "1 week"
    assert multiline_parsed.medicines[2].duration.source_text == "x1week"
    assert multiline_parsed.medicines[3].strength.value == "400mg"
    assert multiline_parsed.medicines[3].frequency.value is None
    assert multiline_parsed.medicines[3].duration.value == "3 months"
    assert multiline_parsed.medicines[3].duration.source_text == "X 3 MONTH"
    assert all(m.medicine_name.review_status == "needs_review" for m in multiline_parsed.medicines)


@pytest.mark.asyncio
async def test_hybrid_trocr_routes_printed_and_handwritten_models_mocked(
    client: AsyncClient,
) -> None:
    """Mock both TrOCR small models and verify routing, method tags, and uncalibrated flags."""
    _, headers = await _register_and_login(
        client,
        full_name="Hybrid OCR User",
        email="rx_hybrid@example.com",
    )
    png_bytes = _make_multiline_prescription_png()
    called_models: list[str] = []

    def fake_infer(_line_img: Image.Image, model_id: str) -> tuple[str, float]:
        called_models.append(model_id)
        idx = len(called_models)
        if idx == 1:
            return "Dr. Kavita Nair", 0.64
        if idx == 2:
            return "Date: 2026-12-20", 0.62
        return "Rx: Cetirizine 10 mg once daily for 5 days", 0.52

    with (
        patch("app.services.ocr_service._infer_line_with_trocr", side_effect=fake_infer),
        patch("app.services.ocr_service._call_groq_structuring") as mock_groq,
    ):
        resp = await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("hybrid_rx.png", png_bytes, "image/png")},
        )
        # Groq must NEVER be called while OCR_GROQ_STRUCTURING_ENABLED=False
        assert mock_groq.call_count == 0

    assert resp.status_code == 201
    data = resp.json()
    assert data["page_count"] == 1
    assert data["processing_status"] == "needs_review"
    assert data["verification_status"] == "needs_review"
    assert settings.OCR_PRINTED_MODEL in called_models
    assert settings.OCR_HANDWRITTEN_MODEL in called_models
    assert data["ocr_pages"][0]["method"] == "trocr_hybrid"
    assert data["ocr_pages"][0]["confidence"] <= 0.68
    assert "Cetirizine" in data["ocr_text"]

    orig = data["original_extraction"]
    assert orig["requires_manual_review"] is True
    assert len(orig["medicines"]) == 1
    assert orig["medicines"][0]["medicine_name"]["value"] == "Cetirizine"
    assert orig["medicines"][0]["medicine_name"]["review_status"] == "needs_review"
    assert any("uncalibrated" in w.lower() for w in orig["warnings"])


@pytest.mark.asyncio
async def test_scanned_pdf_falls_back_to_mocked_trocr(
    client: AsyncClient,
) -> None:
    _, headers = await _register_and_login(
        client,
        full_name="Scanned PDF User",
        email="rx_scan@example.com",
    )
    scanned_pdf = _make_scanned_pdf_with_drawn_lines()

    def fake_infer(_line_img: Image.Image, model_id: str) -> tuple[str, float]:
        return "Rx: Vitamin D3 1000 IU once daily for 14 days", 0.6

    with patch("app.services.ocr_service._infer_line_with_trocr", side_effect=fake_infer):
        resp = await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("scanned.pdf", scanned_pdf, "application/pdf")},
        )

    assert resp.status_code == 201
    data = resp.json()
    assert data["page_count"] == 1
    assert data["ocr_pages"][0]["method"].startswith("trocr")
    assert "Vitamin D3" in data["ocr_text"]


@pytest.mark.asyncio
async def test_optional_groq_structuring_uses_pii_redaction_and_falls_back_safely(
    client: AsyncClient,
) -> None:
    _, headers = await _register_and_login(
        client,
        full_name="Groq Struct User",
        email="rx_groq@example.com",
    )
    pdf_bytes = _make_synthetic_pdf([
        "Patient Name: Secret Patient\nPhone: +91 99887 76655\nDr. Priya Sharma\nRx: Amoxicillin 250 mg twice daily for 5 days"
    ])

    settings.OCR_GROQ_STRUCTURING_ENABLED = True
    settings.GROQ_API_KEY = "test-only-dummy-key"

    captured_prompts: list[str] = []

    async def fake_groq_ok(redacted_text: str) -> dict[str, object]:
        captured_prompts.append(redacted_text)
        return {
            "prescription_date": None,
            "prescribing_doctor": "Dr. Priya Sharma",
            "medicines": [
                {
                    "name": "Amoxicillin",
                    "generic_name": None,
                    "strength": "250 mg",
                    "dosage_instructions": None,
                    "frequency": "twice daily",
                    "duration": "5 days",
                    "route_of_administration": None,
                    "source_text": "Rx: Amoxicillin 250 mg twice daily for 5 days",
                }
            ],
        }

    with patch("app.services.ocr_service._call_groq_structuring", side_effect=fake_groq_ok):
        resp = await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("groq_rx.pdf", pdf_bytes, "application/pdf")},
        )

    assert resp.status_code == 201
    assert len(captured_prompts) == 1
    assert "Secret Patient" not in captured_prompts[0]
    assert "99887" not in captured_prompts[0]
    assert "[REDACTED_PII]" in captured_prompts[0]
    med = resp.json()["original_extraction"]["medicines"][0]
    assert med["medicine_name"]["value"] == "Amoxicillin"
    assert med["medicine_name"]["review_status"] == "needs_review"
    assert med["dosage_instructions"]["value"] is None

    # If Groq fails, falls back to deterministic regex parser cleanly
    with patch(
        "app.services.ocr_service._call_groq_structuring",
        new=AsyncMock(side_effect=RuntimeError("Groq timeout")),
    ):
        fb_resp = await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("fallback_rx.pdf", pdf_bytes, "application/pdf")},
        )
    assert fb_resp.status_code == 201
    assert fb_resp.json()["original_extraction"]["medicines"][0]["medicine_name"]["value"] == "Amoxicillin"


@pytest.mark.asyncio
async def test_missing_hf_model_and_memory_errors_handled_gracefully(
    client: AsyncClient,
) -> None:
    _, headers = await _register_and_login(
        client,
        full_name="Offline OCR User",
        email="rx_offline@example.com",
    )
    png_bytes = _make_multiline_prescription_png()

    with patch(
        "app.services.ocr_service._load_trocr_bundle",
        side_effect=RuntimeError("Unable to load Hugging Face OCR model (offline)."),
    ):
        resp = await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("offline.png", png_bytes, "image/png")},
        )
    assert resp.status_code == 201
    data = resp.json()
    assert data["processing_status"] == "failed"
    assert data["ocr_text"] == ""
    assert "Unable to load Hugging Face OCR model" in (data["error_message"] or "")
    assert data["original_extraction"]["medicines"] == []

    # MemoryError during inference fails safely without crashing server
    with patch(
        "app.services.ocr_service._infer_line_with_trocr",
        side_effect=MemoryError("OOM"),
    ):
        mem_resp = await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("oom.png", png_bytes, "image/png")},
        )
    assert mem_resp.status_code == 201
    assert mem_resp.json()["processing_status"] == "failed"


@pytest.mark.asyncio
async def test_reject_unsupported_empty_oversized_and_spoofed_files(
    client: AsyncClient,
) -> None:
    _, headers = await _register_and_login(
        client,
        full_name="Upload Guard",
        email="rx_guard@example.com",
    )

    assert (
        await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("malware.exe", b"MZ1234", "application/octet-stream")},
        )
    ).status_code == 415

    assert (
        await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
    ).status_code == 400

    big_bytes = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 50))
    assert (
        await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("huge.pdf", big_bytes, "application/pdf")},
        )
    ).status_code == 413

    assert (
        await client.post(
            "/prescriptions/upload",
            headers=headers,
            files={"file": ("fake.pdf", b"not actually a pdf", "application/pdf")},
        )
    ).status_code == 415


@pytest.mark.asyncio
async def test_cross_user_isolation_and_delete_removes_file(
    client: AsyncClient,
    tmp_path: Path,
) -> None:
    _, headers_a = await _register_and_login(client, "User A", "rx_a@example.com")
    _, headers_b = await _register_and_login(client, "User B", "rx_b@example.com")

    pdf_bytes = _make_synthetic_pdf(["Private synthetic prescription content"])
    up_a = await client.post(
        "/prescriptions/upload",
        headers=headers_a,
        files={"file": ("private.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_a.status_code == 201
    rx_id = up_a.json()["id"]

    upload_dir = tmp_path / "uploads"
    assert len(list(upload_dir.iterdir())) == 1

    assert (await client.get("/prescriptions", headers=headers_b)).json() == []
    assert (await client.get(f"/prescriptions/{rx_id}", headers=headers_b)).status_code == 404
    assert (await client.get(f"/prescriptions/{rx_id}/document", headers=headers_b)).status_code == 404
    assert (await client.post(f"/prescriptions/{rx_id}/process", headers=headers_b)).status_code == 404
    assert (
        await client.put(
            f"/prescriptions/{rx_id}/review",
            headers=headers_b,
            json={"medicines": [{"name": "Tampered"}]},
        )
    ).status_code == 404
    assert (
        await client.post(
            f"/prescriptions/{rx_id}/confirm",
            headers=headers_b,
            json={"add_to_medicines": False},
        )
    ).status_code == 404
    assert (await client.delete(f"/prescriptions/{rx_id}", headers=headers_b)).status_code == 404

    assert (await client.delete(f"/prescriptions/{rx_id}", headers=headers_a)).status_code == 204
    assert list(upload_dir.iterdir()) == []
    assert (await client.get(f"/prescriptions/{rx_id}", headers=headers_a)).status_code == 404


@pytest.mark.asyncio
async def test_food_instructions_separate_line_parsing_and_async_stage_upload(
    client: AsyncClient,
) -> None:
    """Verify separate food_instructions vs frequency and background async OCR workflow."""
    import asyncio

    parsed = parse_prescription_text(
        "Dr. Neha Kulkarni\n"
        "Tab. Example Medicine 500 mg\n"
        "1-0-1\n"
        "After food\n"
        "For 5 days\n"
        "Amoxicillin\n"
        "250 mg\n"
        "every 8 hours\n"
        "Before meals\n"
        "For 7 days",
        overall_confidence=0.88,
        from_uncalibrated_ocr=False,
    )
    assert len(parsed.medicines) == 2
    first, second = parsed.medicines
    assert first.medicine_name.value == "Example Medicine"
    assert first.strength.value == "500 mg"
    assert first.frequency_pattern.value == "1-0-1"
    assert first.frequency.value == "Twice daily (Morning and evening)"
    assert first.food_instructions.value == "After food"
    assert first.duration.value == "5 days"
    assert first.duration.source_text == "For 5 days"

    assert second.medicine_name.value == "Amoxicillin"
    assert second.strength.value == "250 mg"
    assert second.frequency.value == "Every 8 hours"
    assert second.food_instructions.value == "Before meals"
    assert second.duration.value == "7 days"
    assert second.duration.source_text == "For 7 days"

    _, headers = await _register_and_login(client, "Async User", "rx_async@example.com")
    pdf_bytes = _make_synthetic_pdf(
        [
            "Date: 2026-12-24\nRx: Cefixime 200 mg\n1-0-1\nAfter food\nFor 5 days"
        ]
    )
    up = await client.post(
        "/prescriptions/upload",
        headers=headers,
        data={"async_ocr": "true"},
        files={"file": ("async_rx.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    rx_id = up.json()["id"]

    # Poll briefly until background OCR completes
    final_rx = up.json()
    for _ in range(30):
        poll = await client.get(f"/prescriptions/{rx_id}", headers=headers)
        assert poll.status_code == 200
        final_rx = poll.json()
        if final_rx["processing_status"] != "processing":
            break
        await asyncio.sleep(0.05)

    assert final_rx["processing_status"] == "needs_review"
    assert final_rx["processing_stage"] == "completed"
    med = final_rx["original_extraction"]["medicines"][0]
    assert med["frequency_pattern"]["value"] == "1-0-1"
    assert med["frequency"]["value"] == "Twice daily (Morning and evening)"
    assert med["food_instructions"]["value"] == "After food"


@pytest.mark.asyncio
async def test_comprehensive_prescription_patterns_forms_and_real_sample() -> None:
    """Task 9: verify all M-A-E patterns, half-doses, food timing, separation, and real cached OCR."""
    parsed = parse_prescription_text(
        "Date: 2026-12-24\n"
        "C. EVION\n400 mg\n0-1-0\nx 3 months\n"
        "Tab. Alpha\n1-0-0\nBefore food\nx 5 days\n"
        "Tab. Beta\n0-0-1\nAfter food\nfor 1 week\n"
        "Tab. Gamma\n1-1-1\nfor 10 days\n"
        "Tab. HalfMed\n1/2-0-1/2\nAfter food\nfor 7 days\n"
        "Syp. LiquidCare\n2 teaspoons\n30 minutes after food\nfor 5 days\n"
        "Price Rs. 450\n"
        "Tab. UnclearMed\nAfter food",
        overall_confidence=0.85,
        from_uncalibrated_ocr=False,
    )
    assert len(parsed.medicines) == 7

    evion, alpha, beta, gamma, halfm, syp, unclear = parsed.medicines
    assert evion.medicine_name.value == "EVION"
    assert evion.medicine_form.value == "Capsule"
    assert evion.strength.value == "400 mg"
    assert evion.frequency_pattern.value == "0-1-0"
    assert evion.morning_dose.value == "0"
    assert evion.afternoon_dose.value == "1"
    assert evion.evening_dose.value == "0"
    assert evion.frequency.value == "Once daily (Afternoon)"
    assert evion.duration.value == "3 months"
    assert evion.duration.source_text == "x 3 months"
    assert evion.start_date.value == "2026-12-24"
    assert evion.end_date.value == "2027-03-23"

    assert alpha.frequency_pattern.value == "1-0-0"
    assert alpha.food_instructions.value == "Before food"
    assert beta.frequency_pattern.value == "0-0-1"
    assert beta.duration.value == "1 week"
    assert gamma.frequency_pattern.value == "1-1-1"
    assert gamma.frequency.value == "Three times daily (Morning, afternoon and evening)"

    assert halfm.frequency_pattern.value == "1/2-0-1/2"
    assert halfm.morning_dose.value == "1/2"
    assert halfm.afternoon_dose.value == "0"
    assert halfm.evening_dose.value == "1/2"

    # Separate strength vs dose_per_administration, 30 min food timing, NO guessed frequency
    assert syp.medicine_form.value == "Syrup"
    assert syp.dose_per_administration.value == "2 teaspoons"
    assert syp.strength.value is None
    assert syp.food_instructions.value == "30 minutes after food"
    assert syp.frequency.value is None  # Must NEVER invent frequency from '2 teaspoons' or 'after food'
    assert syp.duration.value == "5 days"

    assert unclear.frequency.value is None
    assert unclear.food_instructions.value == "After food"

    # Real cached TrOCR regression test on uploaded image if cache is present locally
    real_img = Path("uploads/160be2e26bb84d40b622a1ac230254dc.jpeg")
    if not real_img.exists():
        real_img = Path("backend/uploads/160be2e26bb84d40b622a1ac230254dc.jpeg")
    if real_img.exists():
        from app.services.ocr_service import extract_text_from_document
        prev_local = settings.OCR_LOCAL_FILES_ONLY
        settings.OCR_LOCAL_FILES_ONLY = True
        try:
            pages, combined, err = extract_text_from_document(real_img, "image/jpeg")
        finally:
            settings.OCR_LOCAL_FILES_ONLY = prev_local
        if not err and combined:
            rx_real = parse_prescription_text(combined, overall_confidence=0.5, from_uncalibrated_ocr=True)
            names_lower = " ".join((m.medicine_name.value or "").lower() for m in rx_real.medicines)
            assert len(rx_real.medicines) == 4
            assert "evion" in names_lower
            assert rx_real.medicines[0].duration.value == "3 months"
            assert all(m.medicine_name.review_status == "needs_review" for m in rx_real.medicines)


@pytest.mark.asyncio
async def test_table_based_prescription_parsing_grid_detection_and_partial_preservation() -> None:
    """Task 8: verify table grid detection, row-column parsing, field separation, and partial drafts."""
    from PIL import ImageDraw
    from app.services.ocr_service import _extract_table_structure, extract_text_from_document

    # 1. Structured table row parsing: separate Strength, Days, Morning/Afternoon/Evening, and partial rows
    table_text = (
        "Date: 2026-12-25\n"
        "Row 1 | S.no: 1 | Medicine: Tab. Metformin | Strength: 500 mg | Days: 10 days | Morning: 1 | Afternoon: 0 | Evening: 1\n"
        "Row 2 | S.no: 2 | Medicine: C. Evion | Strength: 400 mg | Days: 3 months | Morning: 0 | Afternoon: 1 | Evening: 0\n"
        "Row 3 | S.no: 3 | Medicine: T. UnclearMed | Days: 5 days\n"
        "Row 4 | S.no: 4 | Medicine: Syp. Gaviscon | Instructions: 2 teaspoons 30 minutes after food\n"
    )
    parsed = parse_prescription_text(table_text, overall_confidence=0.62, from_uncalibrated_ocr=True)
    assert len(parsed.medicines) == 4

    m1, m2, m3, m4 = parsed.medicines
    assert m1.medicine_name.value == "Metformin"
    assert m1.medicine_form.value == "Tablet"
    assert m1.strength.value == "500 mg"
    assert m1.duration.value == "10 days"
    assert m1.frequency_pattern.value == "1-0-1"
    assert m1.morning_dose.value == "1"
    assert m1.afternoon_dose.value == "0"
    assert m1.evening_dose.value == "1"

    assert m2.medicine_name.value == "Evion"
    assert m2.medicine_form.value == "Capsule"
    assert m2.strength.value == "400 mg"
    assert m2.duration.value == "3 months"
    assert m2.frequency_pattern.value == "0-1-0"

    # Partial extraction: medicine name + duration retained; strength & frequency NOT invented
    assert m3.medicine_name.value == "UnclearMed"
    assert m3.medicine_form.value == "Tablet"
    assert m3.strength.value is None
    assert m3.frequency.value is None
    assert m3.duration.value == "5 days"

    # Syrup instructions preserved separately without inventing frequency
    assert m4.medicine_name.value == "Gaviscon"
    assert m4.medicine_form.value == "Syrup"
    assert m4.dose_per_administration.value == "2 teaspoons"
    assert m4.food_instructions.value == "30 minutes after food"
    assert m4.frequency.value is None

    # 2. Synthetic bordered table image -> _extract_table_structure detects rows & columns cleanly
    from PIL import ImageFont

    tbl_img = Image.new("RGB", (900, 360), "white")
    draw = ImageDraw.Draw(tbl_img)
    try:
        tbl_font = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        tbl_font = ImageFont.load_default()
    for y in (40, 110, 180, 250, 320):
        draw.line([(40, y), (860, y)], fill="black", width=3)
    for x in (40, 120, 480, 600, 700, 780, 860):
        draw.line([(x, 40), (x, 320)], fill="black", width=3)
    draw.text((52, 62), "S.no", fill="black", font=tbl_font)
    draw.text((220, 62), "Medicine", fill="black", font=tbl_font)
    draw.text((500, 62), "Strength", fill="black", font=tbl_font)
    draw.text((620, 62), "Days", fill="black", font=tbl_font)
    draw.text((705, 62), "Morning", fill="black", font=tbl_font)
    draw.text((785, 62), "Evening", fill="black", font=tbl_font)
    draw.text((68, 132), "1", fill="black", font=tbl_font)
    draw.text((150, 132), "Tab. Paracetamol", fill="black", font=tbl_font)
    draw.text((500, 132), "500 mg", fill="black", font=tbl_font)
    draw.text((615, 132), "5 days", fill="black", font=tbl_font)

    extracted_tbl = _extract_table_structure(tbl_img)
    assert extracted_tbl is not None
    rows_meta, _, _ = extracted_tbl
    assert len(rows_meta) >= 3
    non_empty_row1 = [c for c in rows_meta[1]["cells"] if c["crop"] is not None]
    assert len(non_empty_row1) >= 3

    # 3. Real cached TrOCR regression test on uploaded printed-table image (if present)
    real_tbl = Path("uploads/d4911ce3ef934cb7bfd81836752466e4.png")
    if not real_tbl.exists():
        real_tbl = Path("backend/uploads/d4911ce3ef934cb7bfd81836752466e4.png")
    if real_tbl.exists():
        prev_local = settings.OCR_LOCAL_FILES_ONLY
        settings.OCR_LOCAL_FILES_ONLY = True
        try:
            t_pages, t_combined, t_err = extract_text_from_document(real_tbl, "image/png")
        finally:
            settings.OCR_LOCAL_FILES_ONLY = prev_local
        if not t_err and t_combined:
            assert t_pages[0].method.endswith("_table")
            rx_tbl = parse_prescription_text(t_combined, overall_confidence=0.45, from_uncalibrated_ocr=True)
            assert len(rx_tbl.medicines) >= 3
            assert all(m.medicine_name.review_status == "needs_review" for m in rx_tbl.medicines)


@pytest.mark.asyncio
async def test_local_trocr_only_and_groq_text_structuring_fallbacks_without_gemini(
    client: AsyncClient,
) -> None:
    """Verify TrOCR + Groq text-only pipeline works without Gemini and handles all failures safely."""
    import json as _json

    # 0. Confirm no Gemini configuration exists on settings
    assert not hasattr(settings, "GEMINI_API_KEY")
    assert not hasattr(settings, "GOOGLE_API_KEY")
    assert not hasattr(settings, "PRESCRIPTION_VISION_ENABLED")
    assert not hasattr(settings, "PRESCRIPTION_VISION_PROVIDER")

    _, headers = await _register_and_login(
        client,
        full_name="TrOCR Groq User",
        email="trocr_groq_pipeline@example.com",
    )
    png_bytes = _make_multiline_prescription_png()

    # 1. Local TrOCR-only extraction (Groq structuring disabled -> Groq is never called)
    prev_en = settings.OCR_GROQ_STRUCTURING_ENABLED
    prev_groq = settings.GROQ_API_KEY
    prev_ai = settings.AI_API_KEY
    try:
        settings.OCR_GROQ_STRUCTURING_ENABLED = False
        settings.GROQ_API_KEY = ""
        settings.AI_API_KEY = ""
        with (
            patch("app.services.ocr_service._infer_line_with_trocr", return_value=("Tab. Paracetamol 500 mg 1-0-1 for 5 days", 0.62)),
            patch("app.services.ocr_service._call_groq_structuring", new=AsyncMock()) as mock_groq_off,
        ):
            resp_local = await client.post(
                "/prescriptions/upload",
                headers=headers,
                files={"file": ("local_only.png", png_bytes, "image/png")},
            )
        assert resp_local.status_code == 201
        assert mock_groq_off.call_count == 0
        body_local = resp_local.json()
        ext_local = body_local["original_extraction"]
        assert ext_local["structuring_method"] == "local_parser"
        assert ext_local["structuring_status"] == "disabled"
        assert "vision_provider" not in ext_local
        assert "vision_api_ms" not in ext_local["timings_ms"]
        assert body_local["local_ocr_extraction"] is None
        assert ext_local["medicines"][0]["medicine_name"]["value"] == "Paracetamol"
        assert ext_local["medicines"][0]["strength"]["value"] == "500 mg"
        assert ext_local["medicines"][0]["frequency_pattern"]["value"] == "1-0-1"

        # 2. Mocked Groq text structuring preserves original OCR + local draft separately
        mock_groq_payload = {
            "prescription_date": "2026-12-25",
            "prescribing_doctor": "Dr. Kavita Nair",
            "general_instructions": "Take with water",
            "follow_up_instructions": "Review after 5 days",
            "medicines": [
                {
                    "name": "EVION",
                    "generic_name": None,
                    "medicine_form": "Capsule",
                    "strength": "400 mg",
                    "dose_per_administration": "1 capsule",
                    "morning_dose": "0",
                    "afternoon_dose": "1",
                    "evening_dose": "0",
                    "bedtime_dose": None,
                    "frequency_pattern": "0-1-0",
                    "frequency": "Afternoon only",
                    "duration": "3 months",
                    "duration_value": "3",
                    "duration_unit": "months",
                    "food_instructions": None,
                    "additional_instructions": None,
                    "dosage_instructions": None,
                    "route_of_administration": "oral",
                    "source_text": "1) C. EVION 400mg 0-1-0 x 3 months",
                },
                {
                    "name": "GAVISCON",
                    "generic_name": None,
                    "medicine_form": "Syrup",
                    "strength": None,
                    "dose_per_administration": "2 teaspoons",
                    "morning_dose": None,
                    "afternoon_dose": None,
                    "evening_dose": None,
                    "bedtime_dose": None,
                    "frequency_pattern": None,
                    "frequency": None,
                    "duration": None,
                    "duration_value": None,
                    "duration_unit": None,
                    "food_instructions": "1/2 hour after food",
                    "additional_instructions": None,
                    "dosage_instructions": "2 teaspoons 1/2 hour after food",
                    "route_of_administration": "oral",
                    "source_text": "2) Syp. Gaviscon 2 tsp 1/2 hour after food",
                },
            ],
        }
        settings.OCR_GROQ_STRUCTURING_ENABLED = True
        settings.GROQ_API_KEY = "dummy-groq-key"
        with (
            patch("app.services.ocr_service._infer_line_with_trocr", return_value=("Patient Name: Secret Person\nTab. Paracetamol 500 mg", 0.55)),
            patch("app.services.ocr_service._call_groq_structuring", new=AsyncMock(return_value=mock_groq_payload)) as mock_groq_ok,
        ):
            resp_groq = await client.post(
                "/prescriptions/upload",
                headers=headers,
                files={"file": ("groq_text.png", png_bytes, "image/png")},
            )
        assert resp_groq.status_code == 201
        captured_ocr_arg = mock_groq_ok.call_args.args[0]
        assert "Secret Person" not in captured_ocr_arg
        body_groq = resp_groq.json()
        ext_groq = body_groq["original_extraction"]
        assert ext_groq["structuring_method"] == "groq_text_structuring"
        assert ext_groq["structuring_status"] == "succeeded"
        assert any("did NOT view the prescription image" in w for w in ext_groq["warnings"])
        assert ext_groq["general_instructions"]["value"] == "Take with water"
        assert ext_groq["follow_up_instructions"]["value"] == "Review after 5 days"
        assert len(ext_groq["medicines"]) == 2
        assert ext_groq["medicines"][0]["medicine_name"]["value"] == "EVION"
        assert ext_groq["medicines"][0]["medicine_name"]["review_status"] == "needs_review"
        assert ext_groq["medicines"][0]["strength"]["value"] == "400 mg"
        assert ext_groq["medicines"][0]["duration_value"]["value"] == "3"
        assert ext_groq["medicines"][0]["duration_unit"]["value"] == "months"
        assert ext_groq["medicines"][1]["dose_per_administration"]["value"] == "2 teaspoons"
        assert ext_groq["medicines"][1]["food_instructions"]["value"] == "1/2 hour after food"
        assert ext_groq["medicines"][1]["frequency"]["value"] is None
        # Local deterministic draft is preserved separately from Groq output
        assert body_groq["local_ocr_extraction"] is not None
        assert body_groq["local_ocr_extraction"]["structuring_method"] == "local_parser"
        assert body_groq["local_ocr_extraction"]["structuring_status"] == "preserved_before_groq"
        assert body_groq["ocr_text"]

        # 3. Missing Groq API key falls back safely to local parser
        settings.GROQ_API_KEY = ""
        settings.AI_API_KEY = ""
        with patch("app.services.ocr_service._infer_line_with_trocr", return_value=("Rx: Cetirizine 10 mg once daily for 5 days", 0.58)):
            resp_missing = await client.post(
                "/prescriptions/upload",
                headers=headers,
                files={"file": ("missing_key.png", png_bytes, "image/png")},
            )
        assert resp_missing.status_code == 201
        ext_missing = resp_missing.json()["original_extraction"]
        assert ext_missing["structuring_method"] == "local_parser"
        assert ext_missing["structuring_status"] == "missing_api_key"
        assert ext_missing["medicines"][0]["medicine_name"]["value"] == "Cetirizine"

        # 4. Invalid key, timeout, API failure, and malformed outputs fall back cleanly
        settings.GROQ_API_KEY = "dummy-groq-key"
        failure_cases = [
            (PermissionError("invalid key"), "invalid_api_key"),
            (TimeoutError("timed out"), "timeout"),
            (ConnectionError("network down"), "api_error"),
            (_json.JSONDecodeError("bad json", "{", 0), "malformed_output"),
        ]
        for err_obj, expected_status in failure_cases:
            with (
                patch("app.services.ocr_service._infer_line_with_trocr", return_value=("Rx: Cetirizine 10 mg once daily for 5 days", 0.58)),
                patch("app.services.ocr_service._call_groq_structuring", new=AsyncMock(side_effect=err_obj)),
            ):
                resp_err = await client.post(
                    "/prescriptions/upload",
                    headers=headers,
                    files={"file": (f"{expected_status}.png", png_bytes, "image/png")},
                )
            assert resp_err.status_code == 201
            ext_err = resp_err.json()["original_extraction"]
            assert ext_err["structuring_method"] == "groq_fallback_to_local"
            assert ext_err["structuring_status"] == expected_status
            assert ext_err["medicines"][0]["medicine_name"]["value"] == "Cetirizine"
            assert not any("gemini" in w.lower() for w in ext_err["warnings"])

        # 5. Malformed JSON structures returned without raising
        for bad_payload in [
            {"medicines": "not-a-list"},
            {"medicines": [123, {"name": None}]},
            {"medicines": []},
        ]:
            with (
                patch("app.services.ocr_service._infer_line_with_trocr", return_value=("Rx: Cetirizine 10 mg once daily for 5 days", 0.58)),
                patch("app.services.ocr_service._call_groq_structuring", new=AsyncMock(return_value=bad_payload)),
            ):
                resp_bad = await client.post(
                    "/prescriptions/upload",
                    headers=headers,
                    files={"file": ("malformed_struct.png", png_bytes, "image/png")},
                )
            assert resp_bad.status_code == 201
            ext_bad = resp_bad.json()["original_extraction"]
            assert ext_bad["structuring_method"] == "groq_fallback_to_local"
            assert ext_bad["structuring_status"] == "malformed_output"
            assert ext_bad["medicines"][0]["medicine_name"]["value"] == "Cetirizine"
    finally:
        settings.OCR_GROQ_STRUCTURING_ENABLED = prev_en
        settings.GROQ_API_KEY = prev_groq
        settings.AI_API_KEY = prev_ai
