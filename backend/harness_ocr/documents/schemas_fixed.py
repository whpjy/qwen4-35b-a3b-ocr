"""Shared requests and the unchanged three-material fixed response contract."""
from typing import Literal
from pydantic import Field, field_validator, model_validator
from .schemas import StrictModel, UploadFile, DocumentInfo, Evidence, EvidenceRef, FieldResult
from .field_schemas import FieldGroup

ValueStatus = Literal["present", "blank", "dash", "unreadable", "not_present", "conflict"]

class FixedExtractRequest(StrictModel):
    document_type: Literal["business_license", "vehicle_certificate", "vehicle_invoice", "registration_certificate", "commercial_insurance", "compulsory_insurance"]
    file: UploadFile | None = None
    files: list[UploadFile] | None = Field(default=None,min_length=1)
    include_evidence: bool = False
    execution_mode: Literal['harness', 'fast', 'three_model_verification', 'three_model_verification_quick'] = 'harness'
    visual_review: bool = True
    verification_time: str | None = None
    liability_standards: list[dict[str,object]] | None = None

    @model_validator(mode="after")
    def supported_uploads(self):
        if (self.file is None)==(self.files is None):
            raise ValueError("Provide either file or files")
        if self.files is not None and self.document_type not in {"registration_certificate","commercial_insurance","compulsory_insurance"}:
            raise ValueError("Multiple files require a registration certificate or insurance policy")
        if self.verification_time is not None or self.liability_standards is not None:
            if self.document_type!='compulsory_insurance': raise ValueError('Compulsory-policy check options require compulsory_insurance')
            from .compulsory_insurance import validate_options
            validate_options(self.verification_time,self.liability_standards)
        return self

class FixedValue(StrictModel):
    key: str
    label: str
    processing_status: Literal["resolved", "needs_review", "not_extracted", "incomplete"]
    # Null means unresolved processing, never a claim of blank/absence.
    value_status: ValueStatus | None = None
    value_original: str = ""
    value_normalized: str | None = None
    source_field_ids: list[str] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    corroborating_evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    review_required: bool = True
    issues: list[str] = Field(default_factory=list)

    @field_validator("value_original", mode="before")
    @classmethod
    def empty_display_value(cls, value):
        # Accept prior null slots when loading a saved V2.2 result, but always
        # emit an empty string for display. Processing/evidence stay separate.
        return "" if value is None else value

    @model_validator(mode="after")
    def consistent_state(self):
        if self.processing_status in {"not_extracted", "incomplete"} and (
                self.value_status is not None or self.value_original):
            raise ValueError("Unprocessed slots must not claim a value state")
        if self.processing_status == "resolved" and self.value_status is None:
            raise ValueError("Resolved slots require an observed value state")
        if self.value_status == "present" and not self.value_original:
            raise ValueError("Present slots require original text")
        if self.value_status in {"blank", "unreadable", "not_present"} and self.value_original:
            raise ValueError("Empty states cannot discard visible text")
        if self.value_status == "conflict" and (self.processing_status != "needs_review" or self.value_original):
            raise ValueError("Conflicts require review and an empty display value")
        return self


class FixedField(FixedValue):
    ordinal: int
    group_id: str | None = None
    field_type: Literal["text", "long_text", "composite"] = "text"
    components: list[FixedValue] = Field(default_factory=list)
    completeness_status: Literal["not_proven"] = "not_proven"


class FixedAudit(StrictModel):
    expected_count: int
    output_count: int
    resolved_count: int
    missing_keys: list[str]
    review_keys: list[str]
    slot_completeness: Literal["complete"] = "complete"
    extraction_status: Literal["resolved", "needs_review", "incomplete"]
    accuracy_status: Literal["not_verified"] = "not_verified"



class FixedExtractionResult(StrictModel):
    schema_version: Literal["2.2"] = "2.2"
    task_id: str
    filename: str
    material_schema_id: str
    document: DocumentInfo
    fixed_fields: list[FixedField]
    field_groups: list[FieldGroup]
    fixed_field_audit: FixedAudit
    fields: list[FieldResult]
    evidence: list[Evidence]
    derived_fields: list[dict[str, object]] = Field(default_factory=list)
    warnings: list[str]
    model_runs: list[dict[str, object]]
