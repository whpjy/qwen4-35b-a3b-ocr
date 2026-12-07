"""Generic label ownership must not rewrite values or erase known fields."""
import copy
from harness_ocr.documents.labels import compatible,canonical_label
from harness_ocr.documents.field_schemas import FieldDefinition,load_schema
from harness_ocr.reading_bindings import repair_reading


def field(key,label,ordinal,aliases=()):
    return FieldDefinition(key=key,label=label,ordinal=ordinal,aliases=list(aliases))


def test_label_presentation_is_normalized_without_touching_values():
    defs=[field('arbitrary','设备编码',1)]
    value=' AB０1* / 保留＊ '
    reading={'fields':[],'extra_fields':[{'key':'ignored','label_original':' 设备 编码＊：','value_original':value}]}
    repair_reading(reading,defs)
    assert reading['fields'][0]['key']=='arbitrary'
    assert reading['fields'][0]['label_original']==' 设备 编码＊：'
    assert reading['fields'][0]['value_original']==value
    assert repair_reading(reading,defs)==[]


def test_parenthesized_synonyms_require_both_names_for_same_field():
    assert compatible('内部编号（产品编码）',['内部编号','产品编码'])
    assert not compatible('内部编号（外部编号）',['内部编号','产品编码'])
    assert not compatible('金额（大写）',['金额'])
    assert not compatible('合计（不含税）',['合计','含税'])
    assert canonical_label('金额（大写）')!=canonical_label('金额（小写）')


def test_unambiguous_extras_are_bound_but_shared_roles_stay_visible():
    defs=[field('one','产品编码',1),field('a','甲方名称',2,['名称']),field('b','乙方名称',3,['名称'])]
    reading={'fields':[],'extra_fields':[
        {'label_original':'产品编码','value_original':'ABC01'},
        {'label_original':'名称','value_original':'不能猜归属'}]}
    repair_reading(reading,defs)
    assert [(f['key'],f['value_original']) for f in reading['fields']]==[('one','ABC01')]
    assert reading['extra_fields'][0]['value_original']=='不能猜归属'


def test_conflicting_extra_cannot_erase_existing_fixed_value():
    defs=[field('one','产品编码',1,['内部编号'])]
    reading={'fields':[{'key':'one','label_original':'产品编码','value_original':'KNOWN1'}],
        'extra_fields':[{'label_original':'内部编号','value_original':'OTHER2'}]}
    before=copy.deepcopy(reading);repairs=repair_reading(reading,defs)
    assert reading==before
    assert repairs[0]['kind']=='extra_fixed_value_conflict_retained'


def test_equal_duplicate_is_deduplicated_and_boolean_native_target_not_promoted():
    defs=[field('one','产品编码',1),FieldDefinition(key='seal',label='有无印章',ordinal=2,native_target='seal.present')]
    reading={'fields':[{'key':'one','label_original':'产品编码','value_original':'A1'}],
        'extra_fields':[{'label_original':'产品编码','value_original':'A1'}, {'label_original':'有无印章','value_original':'是'}]}
    repair_reading(reading,defs)
    assert len(reading['fields'])==1
    assert reading['extra_fields'][0]['label_original']=='有无印章'


def test_vin_parenthesized_label_works_for_every_vehicle_material():
    for kind in ['commercial_insurance','compulsory_insurance','vehicle_certificate','vehicle_invoice','registration_certificate']:
        defs=load_schema(kind).fields
        vin=next(d for d in defs if d.key=='vin')
        assert compatible('VIN 码（车架号）',[vin.label,*vin.aliases])
        reading={'fields':[],'extra_fields':[{'label_original':'VIN 码（车架号）＊','value_original':'RAW0123*'}]}
        repair_reading(reading,defs)
        assert reading['fields'][0]['key']=='vin'
        assert reading['fields'][0]['value_original']=='RAW0123*'
