"""
Pydantic v2 request schemas for document endpoints.

These schemas validate incoming HTTP request bodies for document
upload, supersession, and metadata updates. They are the API contract
and are intentionally decoupled from domain models.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class UploadDocumentRequest(BaseModel):
    """
    Metadata accompanying a document file upload.

    The file itself is received as ``UploadFile`` in the route handler;
    this schema captures the structured metadata sent alongside it.
    """

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        json_schema_extra={
            "examples": [
                {
                    "source": "HR",
                    "tags": ["policy", "onboarding"],
                    "valid_from": "2025-01-01T00:00:00Z",
                }
            ]
        },
    )

    source: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Organisational origin (e.g. 'HR', 'Legal', 'Engineering').",
    )
    tags: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Free-form labels for categorical filtering.",
    )
    valid_from: datetime | None = Field(
        default=None,
        description="Business-effective start date. Defaults to upload time.",
    )
    valid_until: datetime | None = Field(
        default=None,
        description="Business-effective end date. None means indefinitely valid.",
    )


class SupersedeDocumentRequest(BaseModel):
    """
    Request to mark an existing document as superseded by a new one.

    This establishes a directed edge in the supersession graph:
    ``old_document_id`` → ``new_document_id``.
    """

    model_config = ConfigDict(strict=True, frozen=True)

    old_document_id: UUID = Field(
        ...,
        description="The document being superseded.",
    )
    new_document_id: UUID = Field(
        ...,
        description="The document that replaces the old one.",
    )
    reason: str = Field(
        default="",
        max_length=1024,
        description="Human-readable reason for supersession.",
    )
