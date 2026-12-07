"""Named commercial-policy wire protocol for Qwen4 readers."""
import json
import re


def qwen4(config):
    model = getattr(config, 'model', '').lower().rsplit('/', 1)[-1]
    return re.match(r'qwen4(?:[-.:]|$)', model) is not None


def json_object(payload, config):
    """Constrain JSON tasks only; plain OCR text requests remain untouched."""
    if qwen4(config):
        payload['response_format'] = {'type': 'json_object'}
    return payload


def bounded_response_format(definitions):
    """Constrain field placement on the local reader without supplying values."""
    text = {'type': 'string'}
    def obj(properties, required=None):
        return {'type': 'object', 'properties': properties, 'required': list(properties) if required is None else required,
                'additionalProperties': False}
    def array(items):
        return {'type': 'array', 'items': items}
    observation = obj({'key': text, 'label_original': text, 'value_original': text})
    standard = obj({'key': {'type': 'string', 'enum': [d.key for d in definitions]},
                    'label_original': text, 'value_original': text})
    box = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}
    schema = obj({
        'detected_document_type': {'type': 'string', 'enum': ['commercial_insurance', 'unknown', 'other']},
        'page_role': {'type': 'string', 'enum': ['policy', 'special_agreement_attachment', 'unknown']},
        'fields': array(standard),
        'insurance_items': array(obj({'name': text, 'category': {'type': 'string', 'enum': ['main','additional','service','unknown']},
                                     'raw_text': text, 'attributes': array(observation)})),
        'extra_fields': array(observation),
        'special_agreements': array(obj({'text': text, 'kind': {'type': 'string', 'enum': ['policy_text','attachment','reference_only']}})),
        'special_agreements_status': {'type': 'string', 'enum': ['present','absent','unknown']},
        'seal': obj({'present': {'type': ['boolean','null']}, 'text': text}),
        's': array(obj({'bbox': box, 'text': text, 'issuer': text, 'kind': {'type': 'string', 'enum': ['stamp']}})),
        'ar': array(obj({'bbox': box, 'kind': {'type': 'string', 'enum': ['policy_text','attachment']}, 'title': text})),
    })
    return {'type': 'json_schema', 'json_schema': {'name': 'commercial_independent_reading', 'strict': True, 'schema': schema}}


def prompt(definitions, *, compact=False):
    dictionary = [dict(key=d.key, label=d.label, aliases=d.aliases,
        mode=d.extraction_mode, meaning=d.description, role=d.semantic_role,
        scope=d.semantic_scope, anchors=d.text_anchors,
        contextual_aliases=d.contextual_aliases, context_labels=d.context_labels,
        value_slices=[r.model_dump() for r in d.value_slices]) for d in definitions]
    defaults = {'mode': 'labeled_value', 'scope': 'unrestricted'}
    if compact:
        dictionary = [{k:v for k,v in row.items()
            if v not in ('', [], None) and v != defaults.get(k, object())} for row in dictionary]
    example = {
        'detected_document_type': 'commercial_insurance', 'page_role': 'policy',
        'fields': [{'key': 'engine_number', 'label_original': '发动机号码', 'value_original': '示例值'}],
        'insurance_items': [{'name': '险种完整原名', 'category': 'main', 'raw_text': '本行完整原文',
            'attributes': [{'key': '实际属性标签', 'label_original': '实际属性标签', 'value_original': '本行本列原值'}]}],
        'extra_fields': [{'key': '实际额外标签', 'label_original': '实际额外标签', 'value_original': '原值'}],
        'special_agreements': [{'text': '本页特别约定完整原文', 'kind': 'policy_text'}],
        'special_agreements_status': 'present', 'seal': {'present': None, 'text': ''},
        's': [], 'ar': []}
    return ('仅依据当前原图独立逐字识别机动车商业险，不接收其他OCR或标准答案，不猜补。'
        '返回一个合法JSON对象，使用具名对象而非位置数组。以下仅展示结构，示例文字不得抄入结果：'
        + json.dumps(example, ensure_ascii=False, separators=(',', ':')) + '\n'
        'fields.key必须使用字典中的英文key。每个字段对象必须有key、label_original、value_original。'
        'label_original只写图片实际标签；value_original只写该标签对应的值，不包含标签或分隔冒号。'
        '标签须取对应的完整业务栏名，不把币种符号、括号、冒号或单独“大写”附注当作业务标签；金额仍归属于其完整表头。'
        '例如票面“姓名：张某”，标签写“姓名”、值写“张某”，不能写“姓名：张某”。'
        '被保险人、投保人、车主根据版面角色分别识别。text_fragment的完整标题本身就是值，不删标题文字。'
        '金额、字母、数字、单位、逗号、脱敏符号逐字保留，不纠错、不计算、不从格式猜补。'
        '保险期间必须同时输出insurance_start_time和insurance_end_time，值分别取票面起止原文片段；'
        '可以另在extra_fields保存标签为“保险期间”的完整原文，不得只把整段放入一个起止字段。'
        'total_premium取含税总保费小写金额，不取单险保费、不含税金额或大写金额。'
        'insurance_company取票面实际出现的承担责任法人名称；insurer_branch_name取实际承保落款机构全称，'
        '不凭品牌补全法人，不把代理销售机构当承保机构。'
        'insurance_items逐行分为独立对象，名称、category(main/additional/service/unknown)、raw_text和attributes对应同一行。'
        '每个attribute也是具名对象，不用嵌套位置数组；保留所有实际险种、费率、保额、保费和服务次数。'
        'special_agreements完整保留本页特别约定，kind为policy_text或attachment；没有则空数组，status为absent或unknown。'
        'page_role为policy、special_agreement_attachment或unknown；纯通用条款、免责和告知书为unknown，不并入特别约定。'
        'seal.present仅为true/false/null，seal.text抄实际印章文字，不抄页眉。'
        's只定位真实保险人印章，每项为{"bbox":[左,上,右,下],"text":"章内文字","issuer":"机构原文","kind":"stamp"}；'
        'ar为特别约定区域，每项为{"bbox":[左,上,右,下],"kind":"policy_text或attachment","title":"原文标题"}。'
        '坐标相对当前图0到1000；找不到用空数组，Logo、水印、空签章栏不算印章。'
        '未知字段放extra_fields，不借用其他key。无值字段不输出，不返回分析、Markdown、引用或证据编号。'
        + ('输出紧凑JSON，不换行、不缩进；禁止重复同一字段或同一行。字典省略的mode为labeled_value、scope为unrestricted，其余省略项为空；不改变字段含义。' if compact else '') + '字典：'
        + json.dumps(dictionary, ensure_ascii=False, separators=(',', ':')))


def decode(data, definitions):
    """Validate named fields before they can acquire schema meaning."""
    if not isinstance(data, dict):
        raise ValueError('Expected named commercial JSON object')
    native = dict(data)
    regions, agreements = native.pop('s', []), native.pop('ar', [])
    if not isinstance(regions, list) or not isinstance(agreements, list):
        raise ValueError('Invalid visual region lists')
    allowed = {d.key for d in definitions}
    for field in native.get('fields', []):
        if not isinstance(field, dict) or field.get('key') not in allowed:
            raise ValueError('Unknown or malformed named commercial field')
        if not isinstance(field.get('label_original'), str) or not isinstance(field.get('value_original'), str):
            raise ValueError('Commercial text fields require explicit labels and string values')
    return native, regions, agreements
