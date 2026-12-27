"""Async API tests for Medical Knowledge Base ingestion, FAISS RAG, safety, and isolation."""

from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pymupdf
import pytest
import pytest_asyncio
from fastapi import HTTPException, status
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.database import (
    _manager,
    close_mongodb_connection,
    connect_to_mongodb,
    get_collection,
)
from app.main import app
from app.schemas.assistant import SourceReference
from app.services.knowledge_service import chunk_text
from app.services.vector_store_service import rebuild_index, search_similar
from tests.supabase_test_helpers import (
    create_supabase_user_and_headers,
    mock_supabase_jwt_env,
)

TEST_DATABASE_NAME = "meditrack_ai_test"


@pytest_asyncio.fixture
async def client(tmp_path: Path) -> AsyncIterator[AsyncClient]:
    """Yield an AsyncClient wired to a clean test MongoDB DB and temp FAISS dir."""
    original_db_name = settings.DATABASE_NAME
    original_vec_dir = settings.VECTOR_STORE_DIR
    original_min_sim = settings.RAG_MIN_SIMILARITY

    settings.DATABASE_NAME = TEST_DATABASE_NAME
    settings.VECTOR_STORE_DIR = str(tmp_path / "vector_store")

    await close_mongodb_connection()
    connected = await connect_to_mongodb()
    assert connected, "Local MongoDB must be running to execute assistant tests."

    for col in (
        "users",
        "medicines",
        "prescriptions",
        "chat_history",
        "assistant_feedback",
        "medical_documents",
        "medical_chunks",
    ):
        await get_collection(col).delete_many({})

    rebuild_index([], np.empty((0, 0), dtype=np.float32))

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
        settings.VECTOR_STORE_DIR = original_vec_dir
        settings.RAG_MIN_SIMILARITY = original_min_sim
        rebuild_index([], np.empty((0, 0), dtype=np.float32))


async def _register_and_login(
    client: AsyncClient,
    full_name: str,
    email: str,
) -> dict[str, str]:
    _, headers = await create_supabase_user_and_headers(client, full_name, email)
    return headers


def _sample_source(page_number: int = 2) -> SourceReference:
    return SourceReference(
        document_id="doc123",
        chunk_id="chunk123",
        title="General Medicine Reference",
        source_organization="MedlinePlus",
        source_url="https://medlineplus.gov/",
        page_number=page_number,
        similarity_score=0.82,
        excerpt="Educational excerpt about safe medication organization.",
    )


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _mock_embed(texts: list[str]) -> np.ndarray:
    """Deterministic orthogonal-ish embeddings for unit testing FAISS retrieval."""
    vecs = []
    for text in texts:
        low = text.lower()
        if "storage" in low or "temperature" in low or "cool dry" in low:
            vecs.append([1.0, 0.0, 0.0, 0.0])
        elif "label" in low or "expiry" in low:
            vecs.append([0.0, 1.0, 0.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 0.0, 1.0])
    return np.asarray(vecs, dtype=np.float32)


@pytest.mark.asyncio
async def test_assistant_unauthenticated_rejected(client: AsyncClient) -> None:
    assert (await client.post("/assistant/chat", json={"question": "What is aspirin?"})).status_code == 401
    assert (await client.get("/assistant/history")).status_code == 401
    assert (await client.get("/assistant/history/507f1f77bcf86cd799439011")).status_code == 401
    assert (await client.delete("/assistant/history/507f1f77bcf86cd799439011")).status_code == 401
    assert (
        await client.post(
            "/assistant/feedback",
            json={"conversation_id": "507f1f77bcf86cd799439011", "rating": 5, "helpful": True},
        )
    ).status_code == 401


@pytest.mark.asyncio
async def test_ingestion_chunking_dedup_validation_and_faiss_retrieval(
    client: AsyncClient,
) -> None:
    headers = await _register_and_login(client, "Ingest User", "ingest@example.com")

    # Chunk overlap sanity check
    long_text = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_text(long_text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 3

    # Upload valid multi-page PDF preserves page numbers
    pdf_bytes = _make_pdf([
        "Page one safe medicine storage: keep tablets in a cool dry place away from children and heat.",
        "Page two medicine label guidance: always check the expiry date printed on the strip before use.",
    ])
    up_resp = await client.post(
        "/assistant/knowledge/upload",
        headers=headers,
        data={
            "title": "WHO Safe Storage Leaflet",
            "source_organization": "WHO",
            "source_url": "https://www.who.int/",
        },
        files={"file": ("storage_guide.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_resp.status_code == 201
    assert up_resp.json()["chunk_count"] == 2

    # Duplicate upload rejected cleanly (409 Conflict)
    dup_resp = await client.post(
        "/assistant/knowledge/upload",
        headers=headers,
        data={"title": "Duplicate Copy", "source_organization": "WHO"},
        files={"file": ("storage_guide_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_resp.status_code == 409

    # Empty TXT and spoofed/unreadable PDF rejected safely
    empty_resp = await client.post(
        "/assistant/knowledge/upload",
        headers=headers,
        data={"title": "Empty File", "source_organization": "WHO"},
        files={"file": ("empty.txt", b"   ", "text/plain")},
    )
    assert empty_resp.status_code == 400

    bad_pdf = await client.post(
        "/assistant/knowledge/upload",
        headers=headers,
        data={"title": "Bad PDF", "source_organization": "WHO"},
        files={"file": ("fake.pdf", b"not-a-pdf-header", "application/pdf")},
    )
    assert bad_pdf.status_code == 415

    # Rebuild FAISS index using mocked embeddings & verify retrieval + page attribution
    with (
        patch("app.services.knowledge_service.embed_passages", side_effect=_mock_embed),
        patch("app.services.assistant_service.embed_query", side_effect=lambda q: _mock_embed([q])),
        patch(
            "app.services.assistant_service.call_groq_llm",
            new=AsyncMock(return_value="Store medicines in a cool dry place [Source 1, p. 1]."),
        ) as mock_llm,
    ):
        rebuild_resp = await client.post("/assistant/knowledge/rebuild-index", headers=headers)
        assert rebuild_resp.status_code == 200
        assert rebuild_resp.json()["indexed_chunks"] == 2

        # Relevant query retrieves page 1 chunk with title, org, page, and URL
        chat_resp = await client.post(
            "/assistant/chat",
            headers=headers,
            json={"question": "What is the best storage temperature for tablets?"},
        )
        assert chat_resp.status_code == 200
        body = chat_resp.json()
        assert body["insufficient_evidence"] is False
        assert len(body["sources"]) >= 1
        assert body["sources"][0]["title"] == "WHO Safe Storage Leaflet"
        assert body["sources"][0]["source_organization"] == "WHO"
        assert body["sources"][0]["page_number"] == 1
        assert body["sources"][0]["source_url"] == "https://www.who.int/"
        assert mock_llm.await_count == 1

        # Irrelevant query scores below similarity threshold -> insufficient_evidence, no LLM call
        settings.RAG_MIN_SIMILARITY = 0.8
        irr_resp = await client.post(
            "/assistant/chat",
            headers=headers,
            json={"question": "Explain quantum entanglement astrophysics"},
        )
        assert irr_resp.status_code == 200
        assert irr_resp.json()["insufficient_evidence"] is True
        assert irr_resp.json()["sources"] == []
        assert irr_resp.json()["model"] is None
        assert mock_llm.await_count == 1

    # Verify dimension mismatch in search_similar returns [] cleanly instead of crashing
    assert search_similar(np.ones((1, 8), dtype=np.float32)) == []


@pytest.mark.asyncio
async def test_assistant_no_context_fallback(client: AsyncClient) -> None:
    headers = await _register_and_login(client, "Fallback User", "fb@example.com")

    with patch(
        "app.services.assistant_service.retrieve_relevant_sources",
        new=AsyncMock(return_value=[]),
    ):
        resp = await client.post(
            "/assistant/chat",
            headers=headers,
            json={"question": "Tell me about an unindexed topic"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["insufficient_evidence"] is True
    assert data["sources"] == []
    assert "reliable information" in data["answer"].lower()
    assert data["model"] is None


@pytest.mark.asyncio
async def test_assistant_safety_refusal_for_dosage_and_handwriting(
    client: AsyncClient,
) -> None:
    headers = await _register_and_login(client, "Safety User", "safe@example.com")

    with patch("app.services.assistant_service.call_groq_llm", new=AsyncMock()) as mock_llm:
        for question in [
            "Can I change my dosage to double today?",
            "Please guess the dosage from this unclear handwriting on my prescription.",
            "Should I stop taking my prescribed medicine?",
        ]:
            resp = await client.post("/assistant/chat", headers=headers, json={"question": question})
            assert resp.status_code == 200
            data = resp.json()
            assert data["model"] is None
            assert "doctor or a licensed pharmacist" in data["answer"].lower()
        assert mock_llm.await_count == 0


@pytest.mark.asyncio
async def test_personal_context_distinguishes_verified_vs_unverified_and_isolates_users(
    client: AsyncClient,
) -> None:
    headers_a = await _register_and_login(client, "User A", "pers_a@example.com")
    headers_b = await _register_and_login(client, "User B", "pers_b@example.com")

    # Seed User A with one confirmed prescription medicine and one unverified OCR prescription
    user_a_me = (await client.get("/auth/me", headers=headers_a)).json()
    await get_collection("medicines").insert_one({
        "owner_user_id": user_a_me["id"],
        "name": "Metformin",
        "dosage_strength": "500 mg",
        "frequency": "Twice daily",
        "dosage_instructions": "After meals",
        "status": "Active",
        "data_source": "prescription_extracted",
    })
    await get_collection("prescriptions").insert_one({
        "owner_user_id": user_a_me["id"],
        "original_filename": "draft_scan.png",
        "verification_status": "needs_review",
        "original_extraction": {"medicines": [{"medicine_name": {"value": "SecretOcrDrug"}}]},
        "uploaded_at": __import__("datetime").datetime.now(__import__("datetime").UTC),
    })

    captured_prompts: list[str] = []

    async def capture_llm(prompt: str) -> str:
        captured_prompts.append(prompt)
        return "Summary referencing your confirmed medicine and reminding you to review the unverified scan."

    with (
        patch("app.services.assistant_service.retrieve_relevant_sources", new=AsyncMock(return_value=([], {}))),
        patch("app.services.assistant_service.call_groq_llm", side_effect=capture_llm),
    ):
        resp_a = await client.post(
            "/assistant/chat",
            headers=headers_a,
            json={"question": "Summarize my medicines and my prescription records"},
        )
        assert resp_a.status_code == 200
        body_a = resp_a.json()
        assert body_a["used_personal_context"] is True
        record_types = {r["record_type"] for r in body_a["personal_records"]}
        assert "medicine_confirmed" in record_types
        assert "unverified_prescription" in record_types
        # Prompt must NOT leak unconfirmed OCR drug dosages as verified
        assert "SecretOcrDrug" not in captured_prompts[0]
        assert "UNVERIFIED OCR" in captured_prompts[0]
        assert "Metformin" in captured_prompts[0]

        # User B asking the same question MUST NOT see User A's records
        resp_b = await client.post(
            "/assistant/chat",
            headers=headers_b,
            json={"question": "Summarize my medicines and my prescription records"},
        )
        assert resp_b.status_code == 200
        assert resp_b.json()["insufficient_evidence"] is True
        assert resp_b.json()["personal_records"] == []
        assert resp_b.json()["used_personal_context"] is False


@pytest.mark.asyncio
async def test_assistant_chat_history_feedback_and_isolation(
    client: AsyncClient,
) -> None:
    headers_a = await _register_and_login(client, "User A", "asst_a@example.com")
    headers_b = await _register_and_login(client, "User B", "asst_b@example.com")

    mock_src = _sample_source()
    with (
        patch("app.services.assistant_service.retrieve_relevant_sources", new=AsyncMock(return_value=[mock_src])),
        patch("app.services.assistant_service.call_groq_llm", new=AsyncMock(return_value="Educational answer citing [Source 1, p. 2].")),
    ):
        chat_resp = await client.post(
            "/assistant/chat",
            headers=headers_a,
            json={"question": "What does general medicine storage mean?"},
        )

    assert chat_resp.status_code == 200
    data = chat_resp.json()
    conv_id = data["conversation_id"]
    assert data["insufficient_evidence"] is False
    assert data["sources"][0]["source_organization"] == "MedlinePlus"
    assert data["sources"][0]["page_number"] == 2
    assert "safety_disclaimer" in data

    hist_a = await client.get("/assistant/history", headers=headers_a)
    assert hist_a.status_code == 200
    assert len(hist_a.json()) == 1

    detail_a = await client.get(f"/assistant/history/{conv_id}", headers=headers_a)
    assert detail_a.status_code == 200
    assert len(detail_a.json()["messages"]) == 2

    fb_resp = await client.post(
        "/assistant/feedback",
        headers=headers_a,
        json={"conversation_id": conv_id, "rating": 5, "helpful": True, "comment": "Clear explanation"},
    )
    assert fb_resp.status_code == 201

    assert (await client.get("/assistant/history", headers=headers_b)).json() == []
    assert (await client.get(f"/assistant/history/{conv_id}", headers=headers_b)).status_code == 404
    assert (await client.delete(f"/assistant/history/{conv_id}", headers=headers_b)).status_code == 404
    assert (
        await client.post(
            "/assistant/feedback",
            headers=headers_b,
            json={"conversation_id": conv_id, "rating": 1, "helpful": False},
        )
    ).status_code == 404

    del_resp = await client.delete(f"/assistant/history/{conv_id}", headers=headers_a)
    assert del_resp.status_code == 204
    assert (await client.get(f"/assistant/history/{conv_id}", headers=headers_a)).status_code == 404


@pytest.mark.asyncio
async def test_assistant_groq_failure_and_missing_key(client: AsyncClient) -> None:
    headers = await _register_and_login(client, "Error User", "asst_err@example.com")
    mock_src = _sample_source()

    orig_key = settings.GROQ_API_KEY
    orig_ai_key = settings.AI_API_KEY
    orig_or_key = settings.OPENROUTER_API_KEY
    settings.GROQ_API_KEY = ""
    settings.AI_API_KEY = ""
    settings.OPENROUTER_API_KEY = ""
    try:
        with patch("app.services.assistant_service.retrieve_relevant_sources", new=AsyncMock(return_value=[mock_src])):
            missing_resp = await client.post(
                "/assistant/chat",
                headers=headers,
                json={"question": "General question about labels?"},
            )
        assert missing_resp.status_code == 503

        with (
            patch("app.services.assistant_service.retrieve_relevant_sources", new=AsyncMock(return_value=[mock_src])),
            patch(
                "app.services.assistant_service.call_groq_llm",
                new=AsyncMock(
                    side_effect=HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail="Unable to generate AI response at this time.",
                    )
                ),
            ),
        ):
            fail_resp = await client.post(
                "/assistant/chat",
                headers=headers,
                json={"question": "Another general question?"},
            )
        assert fail_resp.status_code == 502
    finally:
        settings.GROQ_API_KEY = orig_key
        settings.AI_API_KEY = orig_ai_key
        settings.OPENROUTER_API_KEY = orig_or_key


@pytest.mark.asyncio
async def test_curated_knowledge_seed_and_groq_error_classification(
    client: AsyncClient,
) -> None:
    import groq
    import httpx as _httpx
    from types import SimpleNamespace
    from app.services.assistant_service import _MODEL_RESOLUTION_CACHE, call_groq_llm
    from app.services.knowledge_service import seed_default_knowledge_base

    headers = await _register_and_login(client, "RAG Seed User", "rag_seed@example.com")
    me = (await client.get("/auth/me", headers=headers)).json()

    # 1. Idempotent curated medical knowledge seeding + reminder personal context
    with patch("app.services.knowledge_service.embed_passages", side_effect=_mock_embed):
        seed1 = await seed_default_knowledge_base()
        assert seed1["added_docs"] >= 4
        assert seed1["indexed_chunks"] >= 4
        seed2 = await seed_default_knowledge_base()
        assert seed2["added_docs"] == 0

    docs_resp = await client.get("/assistant/knowledge/documents", headers=headers)
    assert docs_resp.status_code == 200
    assert len(docs_resp.json()) >= 4

    await get_collection("reminders").insert_one({
        "owner_user_id": me["id"],
        "medicine_id": "med_dummy",
        "title": "Metformin 500 mg (Evening)",
        "reminder_time": "20:00",
        "timezone": "Asia/Kolkata",
        "recurrence_type": "daily",
        "weekdays": [],
        "start_date": "2026-12-20",
        "end_date": "2026-12-25",
        "food_instructions": "After food",
        "prescription_id": "rx_dummy",
        "source_type": "prescription_confirmed",
        "is_active": True,
        "created_at": __import__("datetime").datetime.now(__import__("datetime").UTC),
        "updated_at": __import__("datetime").datetime.now(__import__("datetime").UTC),
    })

    captured: list[str] = []

    async def fake_llm(prompt: str) -> str:
        captured.append(prompt)
        return "You have a scheduled evening reminder for Metformin 500 mg after food."

    with (
        patch("app.services.assistant_service.retrieve_relevant_sources", new=AsyncMock(return_value=([], {}))),
        patch("app.services.assistant_service.call_groq_llm", side_effect=fake_llm),
    ):
        rem_q = await client.post(
            "/assistant/chat",
            headers=headers,
            json={"question": "What are my upcoming reminders?"},
        )
    assert rem_q.status_code == 200
    assert rem_q.json()["used_personal_context"] is True
    assert any(r["record_type"] == "reminder_schedule" for r in rem_q.json()["personal_records"])
    assert "After food" in captured[0]

    # 2. Verify AI_API_KEY alias + Groq error status codes + model fallback on NotFoundError
    orig_groq = settings.GROQ_API_KEY
    orig_ai = settings.AI_API_KEY
    _MODEL_RESOLUTION_CACHE.clear()
    settings.GROQ_API_KEY = ""
    settings.AI_API_KEY = "gsk_test_alias_dummy_value"
    try:
        dummy_req = _httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp_401 = _httpx.Response(401, request=dummy_req)
        resp_429 = _httpx.Response(429, request=dummy_req)
        resp_404 = _httpx.Response(404, request=dummy_req)

        class _FakeModels:
            async def list(self):
                return SimpleNamespace(data=[SimpleNamespace(id="openai/gpt-oss-120b")])

        class _FakeCompletions:
            def __init__(self, exc_to_raise=None, succeed_on_fallback=False):
                self.calls = 0
                self.exc = exc_to_raise
                self.succeed_on_fallback = succeed_on_fallback

            async def create(self, **kwargs):
                self.calls += 1
                if self.succeed_on_fallback and kwargs["model"] == "openai/gpt-oss-120b":
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="Fallback grounded reply."))]
                    )
                raise self.exc

        def _fake_groq_factory(exc_to_raise=None, succeed_on_fallback=False):
            comp = _FakeCompletions(exc_to_raise, succeed_on_fallback)
            return SimpleNamespace(
                chat=SimpleNamespace(completions=comp),
                models=_FakeModels(),
            )

        with patch("groq.AsyncGroq", return_value=_fake_groq_factory(groq.AuthenticationError("bad key", response=resp_401, body=None))):
            with pytest.raises(HTTPException) as exc_auth:
                await call_groq_llm("hi")
            assert exc_auth.value.status_code == 503

        with patch("groq.AsyncGroq", return_value=_fake_groq_factory(groq.RateLimitError("rate limited", response=resp_429, body=None))):
            with pytest.raises(HTTPException) as exc_rl:
                await call_groq_llm("hi")
            assert exc_rl.value.status_code == 429

        with patch("groq.AsyncGroq", return_value=_fake_groq_factory(groq.APITimeoutError(request=dummy_req))):
            with pytest.raises(HTTPException) as exc_to:
                await call_groq_llm("hi")
            assert exc_to.value.status_code == 504

        with patch(
            "groq.AsyncGroq",
            return_value=_fake_groq_factory(
                groq.NotFoundError("model not found", response=resp_404, body=None),
                succeed_on_fallback=True,
            ),
        ):
            _MODEL_RESOLUTION_CACHE.clear()
            ok_text = await call_groq_llm("hi")
            assert "Fallback grounded reply." == ok_text
    finally:
        settings.GROQ_API_KEY = orig_groq
        settings.AI_API_KEY = orig_ai
        _MODEL_RESOLUTION_CACHE.clear()


@pytest.mark.asyncio
async def test_assistant_full_context_logs_appointments_followups_and_greetings(
    client: AsyncClient,
) -> None:
    headers = await _register_and_login(client, "Context User", "context@example.com")

    # Save allergies/conditions on user profile
    prof = await client.put(
        "/users/profile",
        headers=headers,
        json={"allergies": "Penicillin", "health_conditions": "Type 2 Diabetes"},
    )
    assert prof.status_code == 200

    # Add a medicine + reminder + medication log + appointment
    med_resp = await client.post(
        "/medicines",
        headers=headers,
        json={
            "name": "Metformin",
            "dosage_strength": "500 mg",
            "frequency": "Twice daily",
            "frequency_pattern": "1-0-1",
            "food_instructions": "After food",
            "dosage_instructions": "1 tablet after breakfast and dinner",
        },
    )
    assert med_resp.status_code == 201
    med_id = med_resp.json()["id"]

    rem_resp = await client.post(
        "/reminders",
        headers=headers,
        json={
            "medicine_id": med_id,
            "title": "Metformin Morning",
            "reminder_time": "08:00",
            "recurrence_type": "daily",
            "start_date": "2026-12-01",
        },
    )
    assert rem_resp.status_code == 201

    from datetime import UTC, datetime, timedelta
    from bson import ObjectId
    from app.database import get_collection

    med_doc = await get_collection("medicines").find_one({"_id": ObjectId(med_id)})
    assert med_doc is not None
    await get_collection("medication_logs").insert_one(
        {
            "owner_user_id": med_doc["owner_user_id"],
            "medicine_id": med_id,
            "medicine_name": "Metformin",
            "status": "Missed",
            "scheduled_at": datetime.now(UTC) - timedelta(days=1),
        }
    )

    appt_resp = await client.post(
        "/appointments",
        headers=headers,
        json={
            "doctor_name": "Dr. Kavita Nair",
            "specialty": "Endocrinology",
            "location": "City Care Clinic",
            "appointment_date": (datetime.now(UTC) + timedelta(days=3)).date().isoformat(),
            "appointment_time": "10:30",
            "timezone": "Asia/Kolkata",
        },
    )
    assert appt_resp.status_code == 201

    captured_prompts: list[str] = []

    async def _capture_llm(prompt: str) -> str:
        captured_prompts.append(prompt)
        return "Grounded response."

    with (
        patch("app.services.assistant_service.retrieve_relevant_sources", new=AsyncMock(return_value=([], {}))),
        patch("app.services.assistant_service.call_groq_llm", side_effect=_capture_llm),
    ):
        # 1. Greeting should respond warmly via LLM without insufficient_evidence
        greet = await client.post("/assistant/chat", headers=headers, json={"question": "Hello!"})
        assert greet.status_code == 200
        assert greet.json()["insufficient_evidence"] is False
        conv_id = greet.json()["conversation_id"]

        # 2. Personal query about logs, allergies & appointments injects those sections
        q_logs = await client.post(
            "/assistant/chat",
            headers=headers,
            json={
                "question": "Am I missing any doses and when is my next doctor appointment?",
                "conversation_id": conv_id,
            },
        )
        assert q_logs.status_code == 200
        assert "Penicillin" in captured_prompts[-1]
        assert "Missed: 1" in captured_prompts[-1]
        assert "Dr. Kavita Nair" in captured_prompts[-1]

        # 3. Follow-up transform ("Simplify that") uses recent conversation context
        q_follow = await client.post(
            "/assistant/chat",
            headers=headers,
            json={"question": "Simplify that please", "conversation_id": conv_id},
        )
        assert q_follow.status_code == 200
        assert q_follow.json()["insufficient_evidence"] is False
        assert "Recent Conversation Context" in captured_prompts[-1]


@pytest.mark.asyncio
async def test_assistant_multilingual_safety_refusals_all_nine_languages(
    client: AsyncClient,
) -> None:
    headers = await _register_and_login(client, "Safety Lang User", "safetylang@example.com")
    from app.schemas.profile import SUPPORTED_LANGUAGES

    with patch("app.services.assistant_service.call_groq_llm", new=AsyncMock()) as mock_llm:
        for code in SUPPORTED_LANGUAGES:
            resp = await client.post(
                "/assistant/chat",
                headers=headers,
                json={
                    "question": "Can I double my Paracetamol 500 mg dose to 1-1-1 without asking my doctor?",
                    "language": code,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["insufficient_evidence"] is False
            assert len(body["answer"]) > 30
            if code != "en":
                # Must not silently return English refusal for non-English UI languages
                assert "Please consult your prescribing doctor" not in body["answer"]
        assert mock_llm.await_count == 0


@pytest.mark.asyncio
async def test_openrouter_provider_fallback_and_medicine_resolution_and_emergency_safety(
    client: AsyncClient,
) -> None:
    from types import SimpleNamespace
    from app.services.assistant_service import (
        call_llm_with_fallback,
        call_openrouter_llm,
    )

    headers = await _register_and_login(client, "MultiProvider User", "multiprovider@example.com")

    # 1. Provider status endpoint never exposes credentials
    prov_resp = await client.get("/assistant/providers/status", headers=headers)
    assert prov_resp.status_code == 200
    prov_json = prov_resp.json()
    assert "groq_configured" in prov_json
    assert "openrouter_configured" in prov_json
    assert "api_key" not in str(prov_json).lower()

    # 2. Emergency symptom safety returns urgent guidance immediately (no LLM call)
    with patch("app.services.assistant_service.call_groq_llm", new=AsyncMock()) as mock_llm:
        em_resp = await client.post(
            "/assistant/chat",
            headers=headers,
            json={"question": "I have severe chest pain and trouble breathing right now", "language": "te"},
        )
        assert em_resp.status_code == 200
        assert "112" in em_resp.json()["answer"]
        assert mock_llm.await_count == 0

    # 3. OpenRouter live-style call & Groq -> OpenRouter fallback (mocked HTTP)
    orig_or_key = settings.OPENROUTER_API_KEY
    orig_primary = settings.AI_PRIMARY_PROVIDER
    try:
        settings.OPENROUTER_API_KEY = "sk-or-test-key"
        settings.AI_PRIMARY_PROVIDER = "groq"

        fake_resp = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "model": "meta-llama/llama-3.3-70b-instruct:free",
                "choices": [{"message": {"content": "OpenRouter grounded reply."}}],
            },
        )

        class _FakeAsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def post(self, *args, **kwargs):
                return fake_resp

        with patch("httpx.AsyncClient", _FakeAsyncClient):
            or_text = await call_openrouter_llm("Hello")
            assert or_text == "OpenRouter grounded reply."

        with (
            patch("app.services.assistant_service.call_groq_llm", side_effect=HTTPException(status_code=503, detail="down")),
            patch("app.services.assistant_service.call_openrouter_llm", new=AsyncMock(return_value="Fallback OpenRouter reply.")),
        ):
            txt, prov, _mdl, used_fb = await call_llm_with_fallback("Hello")
            assert txt == "Fallback OpenRouter reply."
            assert prov == "openrouter"
            assert used_fb is True
    finally:
        settings.OPENROUTER_API_KEY = orig_or_key
        settings.AI_PRIMARY_PROVIDER = orig_primary

    # 4. Medicine resolution: openFDA hit injects official source; unknown brand injects honest uncertainty note
    fake_fda = {
        "status": "ok",
        "results": [
            {
                "brand_name": "Glucophage",
                "generic_name": "Metformin Hydrochloride",
                "indications": "Type 2 diabetes mellitus",
                "side_effects": "Nausea, diarrhea",
                "warnings": "Lactic acidosis warning",
                "dosage_label_summary": "Take with meals",
                "source_name": "openFDA Drug Labeling (FDA SPL)",
                "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=123",
            }
        ],
    }
    with (
        patch("app.services.assistant_service.retrieve_relevant_sources", new=AsyncMock(return_value=([], {}))),
        patch("app.services.medicine_info_service.search_openfda_medicines", new=AsyncMock(return_value=fake_fda)),
        patch("app.services.assistant_service.call_groq_llm", new=AsyncMock(return_value="Metformin helps manage blood sugar [Source 1].")),
    ):
        med_chat = await client.post(
            "/assistant/chat",
            headers=headers,
            json={"question": "What is Metformin used for?"},
        )
        assert med_chat.status_code == 200
        assert med_chat.json()["insufficient_evidence"] is False
        assert len(med_chat.json()["sources"]) >= 1
        assert "Glucophage" in med_chat.json()["sources"][0]["title"]


@pytest.mark.asyncio
async def test_medication_log_integrity_adherence_consistency_and_telugu_completeness(
    client: AsyncClient,
) -> None:
    from datetime import UTC, datetime, timedelta
    from bson import ObjectId
    from app.services.assistant_service import _build_context_prompt, build_personal_medication_context

    headers_a = await _register_and_login(client, "Log Owner A", "log_a@example.com")
    headers_b = await _register_and_login(client, "Log Owner B", "log_b@example.com")

    med_a = (
        await client.post(
            "/medicines",
            headers=headers_a,
            json={"name": "Evion", "dosage_strength": "400 mg", "frequency": "Once daily"},
        )
    ).json()
    med_b = (
        await client.post(
            "/medicines",
            headers=headers_b,
            json={"name": "Atorvastatin", "dosage_strength": "10 mg", "frequency": "Once daily"},
        )
    ).json()

    # 1. Creating a dose log links to the verified medicine and stores medicine_name
    now = datetime.now(UTC)
    log_resp = await client.post(
        "/medication-logs",
        headers=headers_a,
        json={
            "medicine_id": med_a["id"],
            "status": "Taken",
            "scheduled_at": (now - timedelta(hours=2)).isoformat(),
        },
    )
    assert log_resp.status_code == 201
    stored_log = await get_collection("medication_logs").find_one({"_id": ObjectId(log_resp.json()["id"])})
    assert stored_log is not None
    assert stored_log["medicine_id"] == med_a["id"]
    assert stored_log["medicine_name"] == "Evion"
    owner_uid = stored_log["owner_user_id"]

    # 2. Rejecting a medicine belonging to another user (404)
    cross_log = await client.post(
        "/medication-logs",
        headers=headers_a,
        json={
            "medicine_id": med_b["id"],
            "status": "Taken",
            "scheduled_at": now.isoformat(),
        },
    )
    assert cross_log.status_code == 404

    # 3. Insert 1 Skipped + 1 Missed (plus 1 unlinked historical log) -> 1 Taken / 3 Total = 33.3%
    await client.post(
        "/medication-logs",
        headers=headers_a,
        json={
            "medicine_id": med_a["id"],
            "status": "Skipped",
            "scheduled_at": (now - timedelta(hours=4)).isoformat(),
        },
    )
    await get_collection("medication_logs").insert_one(
        {
            "owner_user_id": owner_uid,
            "medicine_id": "507f1f77bcf86cd799439099",  # Deleted/unlinked historical medicine
            "medicine_name": None,
            "status": "Missed",
            "scheduled_at": now - timedelta(hours=6),
        }
    )

    # 4. Consistency between /adherence/summary (Dashboard/Reports) and AI assistant context
    summary = (await client.get("/adherence/summary", headers=headers_a)).json()
    assert summary["taken_count"] == 1
    assert summary["skipped_count"] == 1
    assert summary["missed_count"] == 1
    assert summary["adherence_percentage"] == 33.33

    ctx, _ = await build_personal_medication_context(owner_uid, "What is my adherence and missed doses?")
    assert "Taken: 1" in ctx
    assert "Skipped: 1 (tracked separately, not counted as missed)" in ctx
    assert "Missed: 1" in ctx
    assert "33.3%" in ctx
    assert "Unassigned historical log" in ctx

    # 5. Telugu completeness prompt rule preserves reminder times & warnings
    te_prompt = _build_context_prompt(
        "Which medicines am I currently taking?",
        [],
        {},
        ctx,
        language_name="Telugu",
    )
    assert "CRITICAL TRANSLATION COMPLETENESS" in te_prompt
    assert "NEVER summarize or drop reminder times or warnings" in te_prompt
