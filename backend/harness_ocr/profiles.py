"""Six canonical material schemas shared by controller, reader and result checks."""
from dataclasses import dataclass
import json
from .documents.field_schemas import load_schema

NAMES={'business_license':'营业执照','vehicle_certificate':'机动车合格证','vehicle_invoice':'机动车销售统一发票',
       'registration_certificate':'机动车登记证','commercial_insurance':'商业险','compulsory_insurance':'交强险'}
@dataclass(frozen=True)
class Profile:
    key: str
    name: str
    @property
    def field_names(self):return tuple(f.key for f in load_schema(self.key).fields)
    @property
    def user_prompt_template(self):return json.dumps(load_schema(self.key).model_dump(mode='json'),ensure_ascii=False)+'\n{{ fields }}\n{{ ocr_text }}'
    def normalize(self,data):
        from .documents.schemas import FieldResult
        from .documents.validation import validate_fields
        from .documents.commercial_insurance import amount
        from .documents.compulsory_insurance import parse_time
        result={}
        for key,raw in data.items():
            if key not in self.field_names:continue
            value=str(raw).strip()
            if not value:result[key]='';continue
            field=FieldResult(field_id='comparison',canonical_key=key,label_original='',value_original=value)
            validate_fields([field]);normalized=field.value_normalized
            if key in {'total_premium','premium_excluding_tax','vat_amount','total_amount','amount_excluding_tax','total_vehicle_vessel_tax'}:
                number=amount(value)
                if number is not None:normalized=format(number,'f')
            if key in {'insurance_start_time','insurance_end_time'}:
                time,precision=parse_time(value)
                if time:normalized=precision+':'+time.isoformat()
            result[key]=normalized or value
        return result
@dataclass
class Profiles:
    profiles: dict
    def get(self,key):
        if key not in self.profiles:raise ValueError('Select one of the six material types')
        return self.profiles[key]
def load_profiles(path=None):return Profiles({k:Profile(k,v) for k,v in NAMES.items()})
