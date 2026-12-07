"""Material field definitions loaded by the shared recognition pipeline."""
from functools import lru_cache
import json
from pathlib import Path
from typing import Literal
from pydantic import Field, model_validator
from ..schemas import StrictModel


class ComponentDefinition(StrictModel):
    key: str
    label: str
    aliases: list[str] = Field(default_factory=list)


class ValueSlice(StrictModel):
    """An explicit printed composite, split by named source spans, never guessed."""
    labels: list[str] = Field(min_length=1)
    pattern: str
    group: str

    @model_validator(mode='after')
    def named_capture(self):
        import re
        compiled = re.compile(self.pattern)
        if self.group not in compiled.groupindex:
            raise ValueError('Value slice requires a declared named capture')
        return self


class FieldDefinition(StrictModel):
    key: str
    label: str
    ordinal: int = Field(ge=1)
    aliases: list[str] = Field(default_factory=list)
    long_text: bool = False
    description: str = ''
    extraction_mode: Literal['labeled_value', 'text_fragment'] = 'labeled_value'
    text_anchors: list[str] = Field(default_factory=list)
    text_extent: Literal['block', 'line', 'cell'] = 'block'
    native_target: Literal['', 'seal.present'] = ''
    semantic_role: str = ''
    semantic_scope: Literal['unrestricted','organization_entity','organizational_unit'] = 'unrestricted'
    allow_entity_component: bool = False
    value_exclusions: list[str] = Field(default_factory=list)
    context_labels: list[str] = Field(default_factory=list)
    context_label_groups: list[list[str]] = Field(default_factory=list)
    context_exclusions: list[str] = Field(default_factory=list)
    context_direction: Literal['before', 'surrounding'] = 'before'
    contextual_aliases: list[str] = Field(default_factory=list)
    value_profile: Literal['','vehicle_plate','vin','case_sensitive_code'] = ''
    value_slices: list[ValueSlice] = Field(default_factory=list)
    group_id: str | None = None
    components: list[ComponentDefinition] = Field(default_factory=list)


class FieldGroup(StrictModel):
    group_id: str
    label: str
    ordinal: int = Field(ge=1)


class MaterialSchema(StrictModel):
    schema_id: str
    document_type: str
    fields: list[FieldDefinition] = Field(min_length=1)
    groups: list[FieldGroup] = Field(default_factory=list)
    excluded_labels: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_definitions(self):
        from ..evidence import canonical_label
        for values in ([f.key for f in self.fields], [f.ordinal for f in self.fields],
                       [g.group_id for g in self.groups], [g.ordinal for g in self.groups]):
            if len(values) != len(set(values)):
                raise ValueError("Duplicate fixed schema identity/order")
        groups = {g.group_id for g in self.groups}
        labels = {}
        for f in self.fields:
            if f.group_id is not None and f.group_id not in groups:
                raise ValueError("Unknown field group")
            if len({c.key for c in f.components}) != len(f.components):
                raise ValueError("Duplicate component key")
            for label in [f.label, *f.aliases]:
                normalized = canonical_label(label)
                if normalized in labels and labels[normalized].key != f.key:
                    other = labels[normalized]
                    if not f.semantic_role or f.semantic_role != other.semantic_role:
                        raise ValueError("Ambiguous fixed field alias")
                labels[normalized] = f
        return self


@lru_cache(maxsize=6)
def load_schema(document_type: str) -> MaterialSchema:
    # Explicit allowlist: no request-controlled paths.
    if document_type not in {"business_license", "vehicle_certificate", "vehicle_invoice", "registration_certificate", "commercial_insurance", "compulsory_insurance"}:
        raise ValueError("Fixed material is not enabled")
    path = Path(__file__).resolve().parents[4] / "config" / "field_schemas" / (document_type + ".json")
    return MaterialSchema.model_validate(json.loads(path.read_text(encoding="utf-8")))
