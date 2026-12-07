"""Only schema-validated, committed business JSON is a completed result."""
import json
from pathlib import Path
from .documents.schemas_fixed import FixedExtractionResult
from .documents.registration import RegistrationResult
from .documents.commercial_insurance import CommercialInsuranceResult
from .documents.compulsory_insurance import CompulsoryResult
from .documents.field_schemas import load_schema

def validate_business(data,kind):
    cls={'registration_certificate':RegistrationResult,'commercial_insurance':CommercialInsuranceResult,'compulsory_insurance':CompulsoryResult}.get(kind,FixedExtractionResult)
    result=cls.model_validate(data,strict=True);schema=load_schema(kind)
    if kind=='commercial_insurance':
        keys=[f.key for f in result.standard_fields]
        required={'insured_name','insurance_start_time','insurance_end_time','vin','engine_number','total_premium','has_insurer_seal','insurer_seal_text'}
        if not required<=set(keys) or len(keys)!=len(set(keys)) or not set(keys)<={f.key for f in schema.fields}:raise ValueError('Invalid commercial dictionary/core fields')
    elif kind=='compulsory_insurance':
        for policy in result.policies:
            keys=[f.key for g in policy.field_groups for f in g.fields]
            if keys!=[f.key for f in schema.fields]:raise ValueError('Invalid compulsory 56-field contract')
    else:
        if [f.key for f in result.fixed_fields]!=[f.key for f in schema.fields]:raise ValueError('Incomplete fixed-field contract')
        if result.document.document_type!=kind:raise ValueError('Business material mismatch')
    return result

def load_committed_result(run_dir,expected_fields=None):
    root=Path(run_dir)
    if not (root/'result.json').is_file():raise FileNotFoundError('No submitted result')
    case=json.loads((root/'case.json').read_text(encoding='utf-8'));state=json.loads((root/'state.json').read_text(encoding='utf-8'))
    wrapper=json.loads((root/'result.json').read_text(encoding='utf-8'))
    if state.get('finalized') is not True or wrapper.get('case_id')!=case['case_id'] or wrapper.get('document')!=case['document']:raise ValueError('Result not committed for this case')
    data=json.loads((root/'business_result.json').read_text(encoding='utf-8'))
    validate_business(data,case['document'])
    if data['task_id']!=case['case_id'] or wrapper.get('business_result')!=data:raise ValueError('Result commit mismatch')
    return wrapper

def committed_result_or_none(run_dir,expected_fields=None):
    try:return load_committed_result(run_dir,expected_fields)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):return None
