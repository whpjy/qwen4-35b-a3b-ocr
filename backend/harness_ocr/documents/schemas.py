"""Evidence and direct fixed-schema model protocol."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

class UploadFile(StrictModel):
    filename: str = Field(min_length=1)
    content_base64: str = Field(repr=False)

class TextSpan(StrictModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("Span must be nonempty and half-open")
        return self


class EvidenceRef(StrictModel):
    evidence_id: str
    role: Literal["label", "value"]
    text_span: TextSpan
    text_exact: str | None = None


class Evidence(StrictModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    evidence_id: str
    evidence_type: Literal["ocr_block", "image_review"]
    page_number: int = Field(ge=1)
    text: str
    source_model: str
    source_run_id: str
    coordinate_space: Literal["page_image"] = "page_image"
    bbox: list[float] | None = None
    ocr_score: float | None = None
    reading_order: int
    region_id: str
    asset_id: str
    verification_status: Literal["model_reading", "human_verified"] = "model_reading"


class FieldResult(StrictModel):
    field_id: str
    canonical_key: str
    label_original: str
    value_original: str
    value_fragments: list[str] = Field(default_factory=list)
    value_normalized: str | None = None
    field_type: Literal["text", "long_text"] = "text"
    extraction_status: Literal["supported", "uncertain", "incomplete"] = "uncertain"
    value_status: Literal["present", "blank", "dash", "unreadable", "not_present"] = "present"
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    corroborating_evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    review_required: bool = True
    validation_issues: list[str] = Field(default_factory=list)



class DocumentInfo(StrictModel):
    document_type: str
    page_count: int
    document_status: Literal["completed", "completed_with_warnings", "incomplete"]
    pages: list[dict[str, object]]

class ModelField(StrictModel):
    key: str
    label_original: str = ""
    value_original: str = ""
    value_status: Literal["present", "blank", "dash", "unreadable", "not_present", "uncertain"] = "present"
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    page_number: int | None = None
    reviewed_page_numbers: list[int] = Field(default_factory=list)

class ModelAnswer(StrictModel):
    detected_document_type: Literal["business_license", "vehicle_certificate", "vehicle_invoice", "unknown", "other"]
    fields: list[ModelField]
