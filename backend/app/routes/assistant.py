"""RAG Medicine Information Assistant & Knowledge Base API routes (JWT protected)."""

from datetime import date

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status

from app.routes.auth import get_current_user
from app.schemas.assistant import (
    ChatRequest,
    ChatResponse,
    ConversationDetailResponse,
    ConversationSummaryResponse,
    FeedbackRequest,
    FeedbackResponse,
    MedicalDocumentIngestRequest,
    MedicalDocumentResponse,
)
from app.schemas.user import UserResponse
from app.services.assistant_service import (
    ask_assistant,
    delete_conversation,
    get_conversation,
    get_provider_status,
    list_conversations,
    submit_feedback,
)
from app.services.knowledge_service import (
    ingest_structured_document,
    ingest_uploaded_knowledge_file,
    list_knowledge_documents,
    rebuild_medical_vector_index,
)

router = APIRouter(prefix="/assistant", tags=["AI Medicine Assistant"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask an educational medicine question using RAG",
)
async def chat(
    payload: ChatRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> ChatResponse:
    """Retrieve grounded medical context and generate an educational answer."""
    return await ask_assistant(current_user.id, payload)


@router.get(
    "/providers/status",
    status_code=status.HTTP_200_OK,
    summary="Check configured AI providers without exposing credentials",
)
async def provider_status(
    _current_user: UserResponse = Depends(get_current_user),
) -> dict:
    """Return safe boolean/model configuration status for Groq and OpenRouter."""
    return get_provider_status()


@router.get(
    "/history",
    response_model=list[ConversationSummaryResponse],
    status_code=status.HTTP_200_OK,
    summary="List authenticated user's assistant conversations",
)
async def history(
    current_user: UserResponse = Depends(get_current_user),
) -> list[ConversationSummaryResponse]:
    """Return all conversations owned by the authenticated user."""
    return await list_conversations(current_user.id)


@router.get(
    "/history/{conversation_id}",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a specific conversation owned by the authenticated user",
)
async def conversation_detail(
    conversation_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> ConversationDetailResponse:
    """Return full messages for one owned conversation."""
    return await get_conversation(current_user.id, conversation_id)


@router.delete(
    "/history/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation owned by the authenticated user",
)
async def remove_conversation(
    conversation_id: str,
    current_user: UserResponse = Depends(get_current_user),
) -> Response:
    """Delete an owned conversation."""
    await delete_conversation(current_user.id, conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit feedback on an assistant conversation",
)
async def feedback(
    payload: FeedbackRequest,
    current_user: UserResponse = Depends(get_current_user),
) -> FeedbackResponse:
    """Record user feedback for an owned assistant conversation."""
    return await submit_feedback(current_user.id, payload)


# Knowledge base management endpoints (public medical sources only)
@router.post(
    "/knowledge/documents",
    response_model=MedicalDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest structured medical knowledge with provenance",
)
async def ingest_document(
    payload: MedicalDocumentIngestRequest,
    _current_user: UserResponse = Depends(get_current_user),
) -> MedicalDocumentResponse:
    """Store and chunk a provenanced medical reference document."""
    return await ingest_structured_document(payload)


@router.post(
    "/knowledge/upload",
    response_model=MedicalDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF or TXT medical knowledge document",
)
async def upload_knowledge_file(
    file: UploadFile = File(...),
    title: str = Form(...),
    source_organization: str = Form(...),
    source_url: str | None = Form(default=None),
    publication_date: date | None = Form(default=None),
    _current_user: UserResponse = Depends(get_current_user),
) -> MedicalDocumentResponse:
    """Ingest a PDF or TXT medical reference document with provenance metadata."""
    return await ingest_uploaded_knowledge_file(
        upload=file,
        title=title,
        source_organization=source_organization,
        source_url=source_url,
        publication_date=publication_date,
    )


@router.get(
    "/knowledge/documents",
    response_model=list[MedicalDocumentResponse],
    status_code=status.HTTP_200_OK,
    summary="List ingested medical knowledge documents",
)
async def list_documents(
    _current_user: UserResponse = Depends(get_current_user),
) -> list[MedicalDocumentResponse]:
    """Return metadata for all ingested public medical knowledge documents."""
    return await list_knowledge_documents()


@router.post(
    "/knowledge/rebuild-index",
    status_code=status.HTTP_200_OK,
    summary="Rebuild the FAISS vector index from MongoDB chunks",
)
async def rebuild_index_endpoint(
    _current_user: UserResponse = Depends(get_current_user),
) -> dict[str, int]:
    """Re-embed stored medical chunks and persist the FAISS index."""
    indexed_count = await rebuild_medical_vector_index()
    return {"indexed_chunks": indexed_count}
