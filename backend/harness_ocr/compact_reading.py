"""Short model wire format; expand into the unchanged native reading protocol."""
import copy
import json
import re

from .documents.bridge import protocol, reader_prompt
from .documents.field_schemas import load_schema


def prompt(kind, fields):
    schema = copy.deepcopy(protocol(kind).model_json_schema())

    def simplify(node):
        if isinstance(node, dict):
            node.pop('title', None)
            node.pop('default', None)
            properties = node.get('properties', {})
            properties.pop('page_number', None)
            if 'label_original' in properties and 'value_original' in properties:
                properties.pop('evidence_refs',None)
                properties['source_blocks']={'type':'array','items':{'type':'string'}}
            if node.get('required'):
                node['required'] = [k for k in node['required'] if k != 'page_number']
            for key in list(properties):
                if key.endswith('_refs') or key == 'evidence_refs':
                    properties[key] = {'type':'array','items':{'type':'object',
                        'properties':{'b':{'type':'string'},'r':{'enum':['label','value']},'t':{'type':'string'}},
                        'required':['b','r','t'],'additionalProperties':False}}
            for value in node.values():
                simplify(value)
        elif isinstance(node,list):
            for value in node:simplify(value)
    simplify(schema)
    definitions_by_name = schema.get('$defs',{})
    reachable = set()
    def collect(node):
        if isinstance(node,dict):
            ref=node.get('$ref','')
            if ref.startswith('#/$defs/'):
                name=ref.split('/')[-1]
                if name not in reachable:
                    reachable.add(name);collect(definitions_by_name[name])
            for key,value in node.items():
                if key!='$defs':collect(value)
        elif isinstance(node,list):
            for value in node:collect(value)
    collect(schema)
    if definitions_by_name:schema['$defs']={k:v for k,v in definitions_by_name.items() if k in reachable}
    # Keep all material-specific extraction/evidence instructions, but do not ask
    # the model to generate Python offsets or fixed provider/page metadata.
    instructions = reader_prompt(kind).split('只返回JSON对象。材料Schema：')[0]
    instructions = instructions.replace('OCR引用本轮blocks的evidence_id和Python Unicode半开索引start/end，text_exact逐字复制；',
        'OCR引用仅输出{b:文字块id,r:label或value,t:逐字引用}，由程序计算字符位置；')
    definitions = load_schema(kind)
    dictionary = [{'key':d.key,'label':d.label,'aliases':d.aliases,
                   **({'long_text':True} if d.long_text else {})} for d in definitions.fields]
    return (instructions+'\n只输出紧凑JSON，不使用代码围栏、缩进或无意义空数组。'
        '保留全部实际字段、险种、属性、登记记录和长文本，不得为缩短输出省略业务内容。'
        '省略未提供值的可选属性，不生成字段分组、序号、模型名、坐标、page_number、字符偏移。'
        '字段必须保留key、label_original、value_original；状态非present时才输出value_status。'
        '每个引用的t必须是对应b中唯一出现的连续原文；多块内容分别引用，保持顺序。'
        '字段只返回source_blocks（覆盖标签和值的文字块id），不要重复抄写引用文字，程序从label_original和value_original精确定位。'
        'raw_text、登记原文及特别约定text必须严格等于该条evidence_refs的t按换行连接；引用必须覆盖全部原文，不得仅引用名称而遗漏金额、属性或条件。'
        '同一块重复出现的文字无法唯一定位时不得任意选择，留待复核。图像读取时省略source_blocks及全部OCR引用，不输出空source_blocks。'
        '\n关注字段：'+json.dumps(fields,ensure_ascii=False,separators=(',',':'))+
        '\n字段字典：'+json.dumps(dictionary,ensure_ascii=False,separators=(',',':'))+
        '\n中间读取协议：'+json.dumps(schema,ensure_ascii=False,separators=(',',':')))


def expand(data, blocks, page):
    """Resolve exact, unique quotes. No fuzzy correction or inferred values."""
    registry = {b.evidence_id:b for b in blocks}

    def visit(value):
        if isinstance(value,list):return [visit(v) for v in value]
        if not isinstance(value,dict):return value
        if set(value) == {'b','r','t'}:
            identity,role,quote = value['b'],value['r'],value['t']
            if not all(isinstance(v,str) for v in (identity,role,quote)) or role not in {'label','value'}:
                raise ValueError('Invalid compact evidence reference')
            block = registry.get(identity)
            start = block.text.find(quote) if block is not None and quote else -1
            unique = start >= 0 and block.text.find(quote,start+1) < 0
            # An invalid/out-of-range reference is retained for existing grounding
            # checks to reject that observation; never silently accept ambiguity.
            if not unique:start = len(block.text)+1 if block is not None else 0
            return {'evidence_id':identity,'role':role,'text_span':{'start':start,'end':start+max(1,len(quote))},'text_exact':quote}
        result={key:visit(v) for key,v in value.items() if key!='source_blocks'}
        if 'source_blocks' in value:
            identities=value['source_blocks']
            if not isinstance(identities,list) or any(not isinstance(i,str) for i in identities):
                raise ValueError('Invalid source_blocks')
            refs=[]
            for role,key in [('label','label_original'),('value','value_original')]:
                quote=value.get(key,'')
                if not quote:continue
                matches=[]
                for identity in dict.fromkeys(identities):
                    block=registry.get(identity)
                    if block is None:continue
                    pos=block.text.find(quote)
                    if pos>=0 and block.text.find(quote,pos+1)<0:
                        matches.append({'evidence_id':identity,'role':role,'text_span':{'start':pos,'end':pos+len(quote)},'text_exact':quote})
                if len(matches)==1:refs.extend(matches)
                else:
                    # Support multi-block long values only when the full value is
                    # exactly the ordered source text, with the required separator.
                    selected=[registry[i] for i in dict.fromkeys(identities) if i in registry and registry[i].text in quote]
                    separator='\n' if '\n' in quote else ' '
                    if role=='value' and selected and separator.join(b.text for b in selected)==quote:
                        refs.extend({'evidence_id':b.evidence_id,'role':role,'text_span':{'start':0,'end':len(b.text)},'text_exact':b.text} for b in selected)
                    else:
                        identity=identities[0] if identities else '__missing_source__'
                        pos=len(registry[identity].text)+1 if identity in registry else 0
                        refs.append({'evidence_id':identity,'role':role,'text_span':{'start':pos,'end':pos+max(1,len(quote))},'text_exact':quote})
            result['evidence_refs']=refs
        return result
    result = visit(data)
    def original_text(value):
        if isinstance(value,dict):
            refs=value.get('evidence_refs',[])
            # Only aggregate source text, never field values: OCR block line wraps
            # are runtime layout metadata. Rejoin verified quotes if and only if
            # every non-whitespace character agrees with the model transcription.
            raw_key='raw_text' if 'raw_text' in value else 'text' if 'text' in value and refs else None
            if raw_key and refs:
                quotes=[]
                for ref in refs:
                    block=registry.get(ref.get('evidence_id'))
                    span=ref.get('text_span',{})
                    start,end=span.get('start',-1),span.get('end',-1)
                    if block is None or not 0<=start<end<=len(block.text):break
                    quote=block.text[start:end]
                    if quote!=ref.get('text_exact'):break
                    quotes.append(quote)
                else:
                    joined='\n'.join(quotes)
                    raw=value[raw_key]
                    if isinstance(raw,str) and re.sub(r'\s','',raw)==re.sub(r'\s','',joined):
                        value[raw_key]=joined
                        name=value.get('name')
                        if isinstance(name,str) and name and name not in joined:
                            # Preserve a wrapped printed coverage name exactly;
                            # never rewrite its letters, punctuation or amounts.
                            pattern=r'\s*'.join(re.escape(c) for c in name if not c.isspace())
                            matches=list(re.finditer(pattern,joined)) if pattern else []
                            if len(matches)==1:value['name']=matches[0].group()
            for child in value.values():original_text(child)
        elif isinstance(value,list):
            for child in value:original_text(child)
    original_text(result)
    # page_number on field readings is fixed runtime metadata, not a prediction.
    def fill(value):
        if isinstance(value,dict):
            if 'key' in value and 'value_original' in value and 'page_number' not in value:
                value['page_number']=page
            for child in value.values():fill(child)
        elif isinstance(value,list):
            for child in value:fill(child)
    fill(result)
    return result


def input_blocks(blocks):
    return [{'id':b.evidence_id,'text':b.text,**({'bbox':b.bbox} if b.bbox else {})} for b in blocks]
