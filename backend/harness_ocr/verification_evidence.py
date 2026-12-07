"""Field-independent OCR evidence matching with boundaries and provenance.

Whitespace normalization is a comparison view, never a rewrite of source text.
Joining is allowed only inside one HTML cell or a bounded geometric value region.
"""
from dataclasses import dataclass
from html.parser import HTMLParser
from functools import lru_cache
import math
import re
import unicodedata
from .documents.labels import compatible, canonical_label
from .value_structure import analyze,at_top_level
from .verification_core import value_norm


@lru_cache(maxsize=8192)
def normalized(value):
    return ''.join(unicodedata.normalize('NFKC', str(value)).split()).upper()


def match_span(text, value, *, multiline=False):
    """Return original codepoint offsets, preserving separators at both ends."""
    needle = normalized(value)
    if not needle:
        return None
    chars, offsets = [], []
    for index, char in enumerate(text):
        for c in unicodedata.normalize('NFKC', char).upper():
            if not c.isspace():
                chars.append(c); offsets.append(index)
    for match in re.finditer(re.escape(needle), ''.join(chars)):
        start, end = offsets[match.start()], offsets[match.end()-1]+1
        if not multiline and any(c in text[start:end] for c in '\r\n\t'):
            continue
        before, after = text[start-1:start], text[end:end+1]
        ascii_word = lambda c: bool(c) and c.isascii() and (c.isalnum() or c == '_')
        cjk = lambda c: bool(c) and '\u4e00' <= c <= '\u9fff'
        if ascii_word(needle[0]) and ascii_word(before) or ascii_word(needle[-1]) and ascii_word(after):
            continue
        if cjk(needle[0]) and cjk(before) or cjk(needle[-1]) and cjk(after):
            continue
        return start, end
    return None


def contains(text, value):
    return match_span(text, value) is not None


@dataclass(frozen=True)
class Fragment:
    identity: str
    text: str
    bbox: tuple | None = None
    score: float | None = None
    page: int = 1
    asset: str = ''
    table: int | None = None
    row: int | None = None
    column: int | None = None
    colspan: int = 1
    rowspan: int = 1

    def ref(self, role, start=0, end=None):
        return {'source_fragment_id': self.identity, 'text': self.text,
                'role': role, 'start': start, 'end': len(self.text) if end is None else end,
                'bbox': list(self.bbox) if self.bbox else None, 'score': self.score,
                'page': self.page, 'asset_id': self.asset,
                'table': self.table, 'row': self.row, 'column': self.column}


class Cells(HTMLParser):
    """Preserve explicit HTML cell/row boundaries, including rowspan/colspan."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.fragments = []; self.tables = []; self.table_count = 0
        self.cell = None; self.outside = []; self.hidden = 0
        self.nested = False

    def handle_starttag(self, tag, attrs):
        if tag in {'script', 'style'}:
            self.hidden += 1
        if tag == 'table':
            if self.tables:self.nested = True
            self.table_count += 1
            self.tables.append({'id':self.table_count,'row':-1,'occupied':{},'column':0})
        elif tag == 'tr' and self.tables:
            table = self.tables[-1];table['row'] += 1;table['column'] = 0
        elif tag in {'td', 'th'} and self.tables:
            table = self.tables[-1];attrs = dict(attrs)
            while table['occupied'].get(table['column'], -1) >= table['row']:
                table['column'] += 1
            def size(key):
                try: return max(1,min(100,int(attrs.get(key,1))))
                except (ValueError,TypeError): return 1
            self.cell = {'text':[], 'table':table['id'],'row':table['row'],'column':table['column'],
                         'rowspan':size('rowspan'),'colspan':size('colspan')}
            for c in range(table['column'],table['column']+self.cell['colspan']):
                table['occupied'][c] = table['row']+self.cell['rowspan']-1
            table['column'] += self.cell['colspan']
        elif tag == 'br':
            (self.cell['text'] if self.cell is not None else self.outside).append('\n')

    def handle_endtag(self, tag):
        if tag in {'script','style'}:
            self.hidden = max(0,self.hidden-1)
        if tag in {'td','th'} and self.cell is not None:
            cell = self.cell;self.cell = None
            text = ''.join(cell.pop('text'))
            self.fragments.append(Fragment('cell:'+str(len(self.fragments)),text,**cell))
        elif tag == 'table' and self.tables:
            self.tables.pop(); self.outside.append('\n')

    def handle_data(self, data):
        if not self.hidden:
            (self.cell['text'] if self.cell is not None else self.outside).append(data)


def _box(value):
    if not isinstance(value,(list,tuple)) or len(value)!=4:
        return None
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in value):
        return None
    return tuple(value) if value[2]>value[0] and value[3]>value[1] else None


def fragments(source):
    if isinstance(source,str):
        source = {'text':source}
    page,asset = source.get('source_page',1),source.get('asset_id','')
    tokens = source.get('tokens')
    if tokens:
        return [Fragment('token:'+str(i),str(t['text']),_box(t.get('bbox')),t.get('score'),
                         t.get('source_page',page),t.get('asset_id',asset))
                for i,t in enumerate(tokens) if t.get('text')]
    text = source.get('text','')
    if re.search(r'<(?:table|td|th)\b',text,re.I):
        parser = Cells();parser.feed(text)
        if parser.nested:return []  # Nested tables need explicit ownership.
        cells = [Fragment(**{**f.__dict__,'page':page,'asset':asset}) for f in parser.fragments]
        outside = ''.join(parser.outside)
        return cells+[Fragment('line:'+str(i),line,page=page,asset=asset)
                      for i,line in enumerate(outside.splitlines()) if line.strip()]
    return [Fragment('line:'+str(i),line,page=page,asset=asset)
            for i,line in enumerate(text.splitlines())]


def _labels(target):
    return list(dict.fromkeys(s for s in target.get('match_labels',[target.get('label',''),*target.get('aliases',[])]) if s))


@lru_cache(maxsize=4096)
def _compact_offsets(text):
    chars=[];offsets=[]
    for i,c in enumerate(text):
        for char in unicodedata.normalize('NFKC',c).upper():
            if not char.isspace():chars.append(char);offsets.append(i)
    return ''.join(chars),offsets


@lru_cache(maxsize=32768)
def _label_span(text,label):
    """Labels must begin a cell/line, not be incidental paragraph mentions."""
    needle = normalized(label).rstrip(':：')
    if not needle:
        return None
    joined,offsets=_compact_offsets(text)
    position=0
    if not joined.startswith(needle):
        # Explicit deictic field declarations can occur after a sentence on
        # the same OCR line. Require a colon and a bounded non-directive prefix.
        declaration=re.search(r'(?:^|[。；;！!？?])((?:本|该|此)[\u4e00-\u9fff]{0,8}?)('+re.escape(needle)+r'):',joined)
        if declaration and not re.search(r'应|请|须|需|不得|不要|不|若|如|将|把|非',declaration[1]):
            a,b=declaration.span(2)
            return offsets[a],offsets[b-1]+1
        statement=re.match(r'((?:本|该|此)[\u4e00-\u9fff]{0,8}?)('+re.escape(needle)+r')(?:为|是):',joined)
        if statement:
            if re.search(r'应|请|须|需|不得|不要|不|若|如|将|把',statement[1]):return None
            a,b=statement.span(2)
            return offsets[a],offsets[b-1]+1
        # Some forms put ':' before a parenthesised label qualifier. It is
        # still the qualified label, not a value for the unqualified field.
        if '(' in needle and ':(' in joined[:80]:
            promoted=[i for i,c in enumerate(joined[:80]) if not (c==':' and joined[i+1:i+2]=='(')]
            label_view=''.join(joined[i] for i in promoted)
            if label_view.startswith(needle):
                end=offsets[promoted[len(needle)-1]]+1
                return offsets[0],end
        prefix=joined.split(':',1)[0]
        if not any(c in prefix[:60] for c in '/|、'):return None
        # A printed composite label can use any explicitly allowed alias:
        # "内部编码/产品编号" still has the label "产品编号". Delimiters
        # are required; incidental mentions inside paragraphs are not labels.
        match=re.match(r'[^:：\n]{1,30}[/|、]'+re.escape(needle),joined)
        if match:
            position=match.end()-len(needle)
            finish=position+len(needle)
        else:
            # Shared suffix alternatives, bounded by actual punctuation or a
            # cell end; never fuzzy-match characters in an OCR value.
            finish=next((i for i,c in enumerate(joined) if c==':'),len(joined))
            if finish>60 or not compatible(joined[:finish],[label]):return None
    else:
        finish=len(needle)
        # An explicitly printed alternative label remains one label even if
        # its second abbreviation is absent from this material's dictionary.
        # Numbers cannot be swallowed as label alternatives.
        composite=joined.split(':',1)[0]
        if finish<len(joined) and joined[finish] in '/|、' and len(composite)<=60:
            parts=re.split(r'[/|、]',composite)
            if len(parts)>1 and all(re.fullmatch(r'[A-Z\u4e00-\u9fff]{2,30}',p) for p in parts):
                finish=len(composite)
    end=offsets[finish-1]+1
    annotation=re.match(r'\s*[（(][^()（）\n]{1,16}[)）](?=\s*[:：]|\s*$)',text[end:])
    if annotation and canonical_label(text[:end+annotation.end()])==canonical_label(text[:end]):
        end+=annotation.end()
    # A longer word is not this label: "名称变更" is not "名称", and
    # "namespace" is not "name". Labels printed without punctuation can
    # still precede a value with a different character class (e.g. "载客6人").
    following=text[end:end+1]
    last=needle[-1]
    if following and not following.isspace() and following not in ':：':
        cjk=lambda c:'\u4e00'<=c<='\u9fff'
        if cjk(last) and cjk(following) and not re.match(r'(?:为|是)\s*[:：]',text[end:]):return None
        if last.isascii() and last.isalnum() and following.isascii() and following.isalnum():return None
    return offsets[0],end


def _standalone(text,label):
    span=_label_span(text,label)
    return span is not None and not normalized(text[span[1]:]).strip(':')


def _is_label(fragment,labels):
    return any(_label_span(fragment.text,label) is not None for label in labels)


def _unknown_inline_label(text):
    match=re.match(r'^\s*[A-Za-z\u4e00-\u9fff][^:：]{0,29}[:：]',text)
    if match and re.search(r'\d{4}\s*(?:年|[-/.])\s*\d{1,2}', match.group()):return False
    return bool(match and at_top_level(text,0,match.end()-1))


def _region_proof(anchor,label,parts,value,kind,label_span=None):
    label_span=label_span or _label_span(anchor.text,label)
    if label_span is None or not parts:
        return None
    # Each part is an exact source span. Joining is a bounded comparison view.
    text='\n'.join(f.text[a:b] for f,a,b in parts)
    span=match_span(text,value,multiline=kind in {'geometry','html_cell'})
    if span is None:
        return None
    begin,end=span;offset=0;refs=[]
    for f,a,b in parts:
        length=b-a
        lo,hi=max(0,begin-offset),min(length,end-offset)
        if lo<hi:refs.append(f.ref('value',a+lo,a+hi))
        offset+=length+1
    if not refs:
        return None
    provenance=[anchor.ref('label',*label_span),*refs]
    # A shared label/value token must not overlap its own label span.
    if any(r['source_fragment_id']==provenance[0]['source_fragment_id'] and r['start']<label_span[1] for r in refs):
        return None
    # Preserve separators inside a shared token (e.g. the literal colon). The
    # role spans remain separate, while the display quote remains original text.
    bounds={}
    for r in provenance:
        key=r['source_fragment_id']
        if key not in bounds:bounds[key]=[r['text'],r['start'],r['end']]
        else:
            bounds[key][1]=min(bounds[key][1],r['start']);bounds[key][2]=max(bounds[key][2],r['end'])
    return {'label':anchor.text[label_span[0]:label_span[1]],'value':value,
            'quote':'\n'.join(text[a:b] for text,a,b in bounds.values()),
            'quote_kind':kind,'fragments':provenance,
            'source_asset_id':anchor.asset,'source_page':anchor.page,
            'value_fragments':[r['text'][r['start']:r['end']] for r in refs]}


def _geometric_parts(anchor,items,labels):
    x0,y0,x1,y1=anchor.bbox;h=max(1,y1-y0);cy=(y0+y1)/2
    same_page=[f for f in items if f.page==anchor.page and f.asset==anchor.asset and f.bbox and f.identity!=anchor.identity]
    # Known labels act as barriers, including labels for other fields.
    barriers=[f for f in same_page if _is_label(f,labels) or re.search(r'[:：]\s*$',f.text)]
    right=[f.bbox[0] for f in barriers if f.bbox[0]>=x1-h*.2 and abs((f.bbox[1]+f.bbox[3])/2-cy)<=h*.8]
    xmax=min(right) if right else max([f.bbox[2] for f in same_page],default=x1)
    column_labels=[f for f in barriers if min(f.bbox[2],x1)>max(f.bbox[0],x0)]
    below=[(f.bbox[1]+f.bbox[3])/2 for f in column_labels if (f.bbox[1]+f.bbox[3])/2>cy+h*.55]
    above=[(f.bbox[1]+f.bbox[3])/2 for f in column_labels if (f.bbox[1]+f.bbox[3])/2<cy-h*.55]
    # Adjacent label centres delimit tightly spaced rows too. Edge margins
    # can miss a neighbouring label when its OCR box almost touches this one.
    ymax=(min(below)+cy)/2 if below else y1+h*3
    ymin=max((max(above)+cy)/2 if above else y0-h*1.4,y0-h*1.4)
    possible=[f for f in same_page if f not in barriers and f.bbox[0]>=x1-h*.25
              and f.bbox[0]<xmax and f.bbox[2]<=xmax+h*.2
              and ymin<=(f.bbox[1]+f.bbox[3])/2<=ymax]
    if not possible:
        return []
    # The first column to the right is the value column. Do not bridge a
    # missing/blank column to distant text merely because the value matches.
    # Follow only the nearest spatial component. An unrecognised label in the
    # next column must not join this value merely because it is in the crop.
    seeds=[f for f in possible if abs((f.bbox[1]+f.bbox[3])/2-cy)<=h*.8]
    if not seeds:
        return []
    seed=min(seeds,key=lambda f:f.bbox[0])
    if seed.bbox[0]-x1>h*8:return []
    connected=[seed]
    remaining=[f for f in possible if f is not seed]
    def adjacent(a,b):
        ax,ay,ar,ab=a.bbox;bx,by,br,bb=b.bbox
        same_row=abs((ay+ab-by-bb)/2)<=h*.55
        horizontal_gap=max(bx-ar,ax-br,0)
        same_column=abs(ax-bx)<=h*.75
        vertical_gap=max(by-ab,ay-bb,0)
        return same_row and horizontal_gap<=h*2 or same_column and vertical_gap<=h*.8
    while True:
        added=[f for f in remaining if any(adjacent(f,p) for p in connected)]
        if not added:break
        connected.extend(added)
        remaining=[f for f in remaining if f not in added]
    possible=connected
    rows=[]
    for f in sorted(possible,key=lambda f:((f.bbox[1]+f.bbox[3])/2,f.bbox[0])):
        center=(f.bbox[1]+f.bbox[3])/2
        if rows and abs(center-rows[-1][0])<=h*.55:
            rows[-1][1].append(f)
        else:rows.append((center,[f]))
    result=[]
    for _,row in rows:
        row.sort(key=lambda f:f.bbox[0])
        # Broken columns/very large horizontal gaps cannot be inferred away.
        if any(b.bbox[0]-a.bbox[2]>h*2 for a,b in zip(row,row[1:])):
            return []
        result.extend((f,0,len(f.text)) for f in row)
    return result if len(result)<=12 else []


def _context_regions(items,target,aliases):
    """Prove the intersection of an explicit row name and column header."""
    context=normalized(target['context'])
    rows=[f for f in items if normalized(f.text)==context]
    if len(rows)!=1:return  # Repeated row names require an explicit row identity.
    for row in rows:
        headers=[(f,label) for f in items for label in aliases if _standalone(f.text,label)
                 and f.page==row.page and f.asset==row.asset]
        for header,label in headers:
            parts=[];kind='html_cell'
            if row.table is not None and header.table==row.table and header.row<row.row and header.colspan==1:
                # A repeated header uses the nearest preceding header row.
                if any(f.table==row.table and f.column==header.column and header.row<f.row<row.row
                       and _standalone(f.text,label) for f in items):continue
                cells=[f for f in items if f.table==row.table and f.row==row.row
                       and f.column==header.column and f.colspan==1]
                if len(cells)==1:parts=[(cells[0],0,len(cells[0].text))]
            elif row.bbox and header.bbox and header.bbox[3]<row.bbox[1]:
                kind='geometry';h=max(1,header.bbox[3]-header.bbox[1]);cx=(header.bbox[0]+header.bbox[2])/2
                cy=(row.bbox[1]+row.bbox[3])/2
                same=[f for f in items if f.bbox and f.page==row.page and f.asset==row.asset]
                peers=[f for f in same if f.identity!=header.identity and
                       abs((f.bbox[1]+f.bbox[3]-header.bbox[1]-header.bbox[3])/2)<=h*.55]
                left=max([(sum(f.bbox[::2])/2+cx)/2 for f in peers if sum(f.bbox[::2])/2<cx],default=header.bbox[0]-h)
                right=min([(sum(f.bbox[::2])/2+cx)/2 for f in peers if sum(f.bbox[::2])/2>cx],default=header.bbox[2]+h)
                values=[f for f in same if f.identity not in {row.identity,header.identity}
                        and left<(f.bbox[0]+f.bbox[2])/2<right and
                        abs((f.bbox[1]+f.bbox[3])/2-cy)<=max(h,row.bbox[3]-row.bbox[1])*.55]
                # Multiple tokens/cells on this axis need more layout evidence.
                if len(values)==1:parts=[(values[0],0,len(values[0].text))]
            if parts:
                yield {'anchor':header,'label':label,'parts':parts,'kind':kind,
                       'label_span':_label_span(header.text,label),'context_fragments':[row.ref('label')]}


def regions(source,target):
    items=fragments(source);aliases=_labels(target)
    labels=list(dict.fromkeys([*target.get('field_labels',[]),*aliases]))
    if target.get('context'):
        yield from _context_regions(items,target,aliases)
        return
    for i,anchor in enumerate(items):
        positions=[0]
        if not anchor.bbox and len(anchor.text)<1000 and any(_label_span(anchor.text,s) for s in labels):
            positions.extend(m.end() for m in re.finditer(r'\s+|[;；|]',anchor.text))
        positions=positions[:64]
        for label in sorted(aliases,key=lambda v:len(normalized(v)),reverse=True):
            # Plain OCR often puts several key:value pairs on one line. Permit
            # a later key only when the line already starts with a known key.
            for position in positions:
                declared_slice_span=False
                span=_label_span(anchor.text[position:],label)
                if span is None and position==0 and target.get('value_slices'):
                    # Explicit composite syntax may touch its printed label
                    # without punctuation. The full declared pattern must
                    # match, so incidental prose cannot become a field.
                    from .reading_bindings import slice_match
                    compact, offsets = _compact_offsets(anchor.text)
                    needle=normalized(label).rstrip(':：')
                    if needle and compact.startswith(needle) and len(offsets)>=len(needle):
                        end=offsets[len(needle)-1]+1
                        if slice_match(label,anchor.text[end:],target['value_slices']) is not None:
                            span=(offsets[0],end)
                            declared_slice_span=True
                if span is None:continue
                span=(span[0]+position,span[1]+position)
                if any(len(normalized(other).rstrip(':：'))>len(normalized(label).rstrip(':：'))
                       and _label_span(anchor.text[position:],other) is not None for other in aliases):continue
                # Parenthesised qualifiers can identify a different field,
                # not merely decorate this label. Use the longest observed
                # schema label, including labels owned by other fields.
                if not declared_slice_span and any(other not in aliases and (s:=_label_span(anchor.text[position:],other)) is not None
                       and s[1]+position>span[1] for other in labels):continue
                yield from _anchor_regions(anchor,label,span,position,items,i,labels)


def _anchor_regions(anchor,label,span,position,items,index,labels):
    # Inline label/value, with a following known label as a hard stop.
    start=span[1]
    predicate=re.match(r'(?:为|是)\s*[:：]',anchor.text[start:])
    if predicate:start+=predicate.end()
    while start<len(anchor.text) and anchor.text[start] in ' \t:：':start+=1
    end=len(anchor.text)
    for other in labels:
        if normalized(other)==normalized(label):continue
        for match in re.finditer(re.escape(other),anchor.text[start:]):
            if at_top_level(anchor.text,start,start+match.start()):end=min(end,start+match.start())
    # Also stop at a new explicit key:value pair whose key is absent
    # from the schema; unknown fields are still field boundaries.
    for next_label in re.finditer(r'\s+[A-Za-z\u4e00-\u9fff][^\s:：]{0,29}\s*[:：]',anchor.text[start:]):
        if re.search(r'\d{4}\s*(?:年|[-/.])\s*\d{1,2}',next_label.group()):continue
        if at_top_level(anchor.text,start,start+next_label.start()):end=min(end,start+next_label.start())
    base={'anchor':anchor,'label':label,'label_span':span}
    if start<end:
        yield {**base,'parts':[(anchor,start,end)],
               'kind':'html_cell' if anchor.table is not None else 'text_span'}
    # Only standalone label fragments can own another value cell.
    if position or not _standalone(anchor.text,label):return
    if anchor.bbox:
        parts=_geometric_parts(anchor,items,labels)
        kind='geometry'
    elif anchor.table is not None:
        adjacent=[f for f in items if f.table==anchor.table and f.row==anchor.row
                  and f.column==anchor.column+anchor.colspan]
        parts=[(f,0,len(f.text)) for f in adjacent if not _is_label(f,labels)];kind='html_cell'
    else:
        # Without coordinates or a cell structure, only one adjacent
        # line is supported. Never concatenate arbitrary following rows.
        next_line=items[index+1:index+2]
        adjacent=[f for f in next_line if f.table is None and not f.bbox and not _is_label(f,labels)
                  and f.page==anchor.page and f.asset==anchor.asset
                  and not _unknown_inline_label(f.text)]
        parts=[(f,0,len(f.text)) for f in adjacent];kind='text_span'
    if parts:yield {**base,'parts':parts,'kind':kind}



def _proof(region,value):
    proof=_region_proof(region['anchor'],region['label'],region['parts'],value,
                        region['kind'],region.get('label_span'))
    if proof and region.get('context_fragments'):proof['context_fragments']=region['context_fragments']
    return proof


def is_text_fragment(target):
    return target.get('extraction_mode') == 'text_fragment' or target.get('self_label_value', False)


def _presentation_span(fragment):
    text = fragment.text
    start, end = len(text)-len(text.lstrip()), len(text.rstrip())
    if fragment.bbox is None and fragment.table is None:
        heading = re.match(r'#{1,6}[ \t]+', text[start:end])
        if heading:start += heading.end()
    return start, end


def fragment_proofs(source, target):
    """A title/name owns its own spans, never the cell to its right.

    Anchors select a complete block. Matching a substring cannot certify a
    shortened value. Line joins require adjacent geometry outside tables.
    """
    items = fragments(source)
    anchors = target.get('text_anchors') or [target.get('initial_value') or target.get('label', '')]
    anchors = [a for a in anchors if normalized(a)]
    found = []
    for anchor in items:
        joined, offsets = _compact_offsets(anchor.text)
        label = next((a for a in sorted(anchors, key=lambda a: len(normalized(a)), reverse=True)
                      if normalized(a) in joined), None)
        if label is None or any(c in anchor.text for c in ':：;；。'):
            continue
        if target.get('text_extent') == 'cell' and anchor.table is None and not any(
                normalized(anchor.text) == normalized(a) for a in anchors):
            continue  # Plain/merged OCR lines do not establish column boundaries.
        block = [anchor]
        if target.get('text_extent') == 'line' and anchor.bbox and anchor.table is None:
            h = max(1, anchor.bbox[3]-anchor.bbox[1]); cy = (anchor.bbox[1]+anchor.bbox[3])/2
            peers = sorted([f for f in items if f.bbox and f.table is None and f.page == anchor.page
                            and f.asset == anchor.asset and not any(c in f.text for c in ':：;；。')
                            and abs((f.bbox[1]+f.bbox[3])/2-cy) <= h*.45], key=lambda f: f.bbox[0])
            index = peers.index(anchor); left = right = index
            while left and peers[left].bbox[0]-peers[left-1].bbox[2] <= h*1.5:
                left -= 1
            while right+1 < len(peers) and peers[right+1].bbox[0]-peers[right].bbox[2] <= h*1.5:
                right += 1
            block = peers[left:right+1]
        parts = [(f, *_presentation_span(f)) for f in block]
        value = ''.join(f.text[a:b] for f,a,b in parts)
        if not 0 < len(normalized(value)) <= target.get('review_limit', 50):
            continue
        position = joined.index(normalized(label)); span = (offsets[position], offsets[position+len(normalized(label))-1]+1)
        refs = [anchor.ref('label', *span), *[f.ref('value', a, b) for f,a,b in parts]]
        found.append({'label': anchor.text[span[0]:span[1]], 'value': value,
            'quote': '\n'.join(f.text[a:b] for f,a,b in parts), 'quote_kind': 'text_fragment',
            'fragments': refs, 'source_asset_id': anchor.asset, 'source_page': anchor.page,
            'value_fragments': [f.text[a:b] for f,a,b in parts]})
    # A real descriptive label such as "document name" can still introduce a
    # text fragment. Content anchors themselves must never become key labels.
    content = {normalized(a) for a in anchors}
    labels = [a for a in _labels(target) if normalized(a) not in content]
    if labels:
        explicit = {**target, 'match_labels': labels,
                    'field_labels': [a for a in target.get('field_labels', []) if normalized(a) not in content]}
        for region in regions(source, explicit):
            region = {**region, 'parts': [(f, max(a, _presentation_span(f)[0]), min(b, _presentation_span(f)[1]))
                                        for f,a,b in region['parts']]}
            raw = ('' if region['kind'] == 'geometry' else '\n').join(f.text[a:b] for f,a,b in region['parts']).strip()
            if raw and any(normalized(a) in normalized(raw) for a in anchors):
                if proof := _proof(region, raw):
                    found.append(proof)
    unique = {tuple((r['source_fragment_id'],r['start'],r['end']) for r in p['fragments'] if r['role']=='value'): p for p in found}
    return list(unique.values())


def proofs(source,target,value):
    if is_text_fragment(target):
        return [p for p in fragment_proofs(source, target) if value_norm(p['value'], target) == value_norm(value, target)]
    found=[]
    for region in regions(source,target):
        from .reading_bindings import slice_region
        region = slice_region(region, target)
        if region is None:continue
        raw=('' if region['kind']=='geometry' else '\n').join(f.text[a:b] for f,a,b in region['parts']).strip()
        structure=analyze(raw)
        if structure['attributes'] and normalized(value)!=normalized(raw) and match_span(
                structure['primary'],value,multiline=region['kind'] in {'geometry','html_cell'}) is None:
            continue  # A child attribute cannot corroborate its parent's value.
        if proof:=_proof(region,value):
            # The source span, rather than a case-folded model value, is proof.
            if value_norm(''.join(proof['value_fragments']), target) == value_norm(value, target):
                found.append(proof)
    # Multiple unrelated occurrences do not establish role/record identity.
    unique={tuple((r['source_fragment_id'],r['start'],r['end']) for r in p['fragments']):p for p in found}
    return list(unique.values())


def discover(source,target):
    """Read complete bounded values directly from this source, without Qwen."""
    if is_text_fragment(target):return fragment_proofs(source, target)
    found=[]
    for region in regions(source,target):
        from .reading_bindings import slice_region
        region = slice_region(region, target)
        if region is None:continue
        shared=any(compatible(region['label'],[label]) for label in target.get('shared_labels',[]))
        sliced=any(compatible(region['label'],r['labels']) for r in target.get('value_slices',[]))
        if shared and not target.get('semantic_role') and not sliced:continue
        raw=('' if region['kind']=='geometry' else '\n').join(f.text[a:b] for f,a,b in region['parts']).strip()
        structure=analyze(raw);value=structure['primary']
        if re.fullmatch(r'[（(][^()（）]{1,20}[)）]',value):continue
        if value and (proof:=_proof(region,value)):
            if shared and not sliced:
                proof=attach_role_context(source,target,proof)
                if not proof.get('role_context_verified'):continue
            if structure['attributes']:proof['value_structure']=structure
            found.append(proof)
    unique={tuple((r['source_fragment_id'],r['start'],r['end']) for r in p['fragments']):p for p in found}
    return list(unique.values())


def has_label(source,target):
    return any(_label_span(f.text,label) is not None for f in fragments(source) for label in _labels(target))


def grouped_role_context(items, anchor, target):
    """A schema-declared group of local labels may identify a form section.

    Every group needs a distinct, literal label on the same page/asset, after
    the anchor in a small text window or below it in the same geometric column.
    This is shared layout evidence, not another independent OCR/model vote.
    """
    groups=target.get('context_label_groups',[])
    if len(groups)<2 or any(not group for group in groups):return None
    index=items.index(anchor)
    def nearby(marker, exclusion=False):
        if marker.page!=anchor.page or marker.asset!=anchor.asset:return False
        if anchor.table is not None or marker.table is not None:
            return (anchor.table is not None and marker.table==anchor.table and
                anchor.row<=marker.row<=anchor.row+4 and marker.column==anchor.column)
        if anchor.bbox and marker.bbox:
            h=max(1,anchor.bbox[3]-anchor.bbox[1])
            return (abs(marker.bbox[0]-anchor.bbox[0])<=h*4 and
                anchor.bbox[1]-(h*2 if exclusion else 0)<=marker.bbox[1]<=anchor.bbox[3]+h*8)
        if not anchor.bbox and not marker.bbox:
            delta=items.index(marker)-index
            return (-2 if exclusion else 1)<=delta<=8
        return False
    for marker in items:
        if nearby(marker,exclusion=True) and any(_label_span(marker.text,label) is not None
                for label in target.get('context_exclusions',[])):
            return None
    refs=[];used={anchor.identity}
    for labels in groups:
        matches=[(marker,span) for marker in items if marker.identity not in used and nearby(marker)
            for label in labels if (span:=_label_span(marker.text,label)) is not None]
        unique={marker.identity:(marker,span) for marker,span in matches}
        if len(unique)!=1:return None
        marker,span=next(iter(unique.values()));used.add(marker.identity)
        refs.append(marker.ref('label',*span))
    return refs


def attach_role_context(source,target,proof):
    if not proof or not target.get('semantic_role'):return proof
    labels=target.get('context_labels',[])
    if compatible(proof['label'],labels):
        return {**proof,'semantic_role':target['semantic_role'],'role_context_verified':True}
    items=fragments(source);anchor_id=proof['fragments'][0]['source_fragment_id']
    anchor=next((f for f in items if f.identity==anchor_id),None)
    if anchor is None:return proof
    for index,marker in enumerate(items):
        if not any(_standalone(marker.text,label) for label in labels):continue
        if marker.page!=anchor.page or marker.asset!=anchor.asset:continue
        near=False
        if marker.table is not None and marker.table==anchor.table:
            near=marker.row<=anchor.row<marker.row+marker.rowspan and marker.column<anchor.column
        elif marker.bbox and anchor.bbox:
            h=max(1,anchor.bbox[3]-anchor.bbox[1]);dx=max(anchor.bbox[0]-marker.bbox[2],0)
            dy=max(anchor.bbox[1]-marker.bbox[3],marker.bbox[1]-anchor.bbox[3],0)
            near=marker.bbox[0]<=anchor.bbox[0] and dx<=h*6 and dy<=h*4
        elif marker.table is None and not marker.bbox and not anchor.bbox:
            a=items.index(anchor);near=index<a<=index+3
            if target.get('context_direction')=='surrounding':
                near=0<abs(index-a)<=3 and not any(
                    _label_span(f.text,label) is not None
                    for j,f in enumerate(items) if abs(j-a)<=abs(index-a)
                    and f.page==anchor.page and f.asset==anchor.asset
                    for label in target.get('context_exclusions',[]))
        if near:return {**proof,'semantic_role':target['semantic_role'],'role_context_verified':True,
                        'context_fragments':[*proof.get('context_fragments',[]),marker.ref('label')]}
    group_refs=grouped_role_context(items,anchor,target)
    if group_refs:
        existing=proof.get('context_fragments',[])
        return {**proof,'semantic_role':target['semantic_role'],'role_context_verified':True,
            'role_context_basis':'declared_local_label_groups',
            'context_fragments':[*existing,*[r for r in group_refs if r not in existing]]}
    return proof


def supported(source,target,value):
    found=proofs(source,target,value)
    return found[0] if len(found)==1 else None


def extracted_proof(source,target,candidate):
    if not isinstance(candidate,dict):return None
    value,label,quote=(candidate.get(k,'') for k in ('value','label','quote'))
    if not all(isinstance(v,str) and v.strip() for v in (value,label,quote)):return None
    if is_text_fragment(target):
        proof = supported(source, target, value)
        if proof is None or normalized(value) not in normalized(quote):return None
        return proof if normalized(quote) in normalized(proof['quote']) else None
    if not any(_standalone(label,a) for a in _labels(target)):return None
    proof=supported(source,target,value)
    if proof is None:return None
    # The model quote must exist in the verified region; matching the correct
    # value does not excuse fabricated prose or text borrowed from another cell.
    if value_norm(quote, target) not in value_norm(proof['quote'], target):return None
    structure=analyze(value)
    if structure['attributes']:
        main=supported(source,target,structure['primary'])
        if main is None:return None
        proof={**main,'value_structure':structure,'model_value':value}
    return proof
