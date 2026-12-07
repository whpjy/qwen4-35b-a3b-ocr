"""Conservative value boundaries, independent of document and field names.

Only an explicit suffix container of named key:value attributes can be split.
Ordinary qualifiers, multiple unexplained numbers and ambiguous syntax stay raw.
All offsets refer to the unmodified input string.
"""
import re


def analyze(value):
    text=str(value)
    result={'raw':text,'primary':text,'primary_span':{'start':0,'end':len(text)},
            'attributes':[],'kind':'literal'}
    stack=[];groups=[];pairs={')':'(', '）':'（'}
    for i,char in enumerate(text):
        if char in '(（':stack.append((char,i))
        elif char in ')）':
            if not stack or stack[-1][0]!=pairs[char]:return result
            _,start=stack.pop()
            if not stack:groups.append((start,i))
    if stack or not groups:return result
    # Require a nonempty main value followed ONLY by complete attribute groups.
    start=groups[0][0]
    primary=text[:start].strip()
    if not primary:return result
    attributes=[]
    for index,(a,b) in enumerate(groups):
        stop=groups[index+1][0] if index+1<len(groups) else len(text)
        tail=text[b+1:stop]
        marker=text[a+1:b].strip()
        if ':' not in marker and '：' not in marker:
            # A labelled suffix after an explicit attribute group, such as
            # "(版本)B2", is another attribute. Ordinary parenthesised names
            # remain untouched because they lack a preceding key:value group.
            if not attributes or not re.fullmatch(r'[^()（）\n,，;；]{1,20}',marker) or not any(c.isalpha() for c in marker) or not tail.strip():return result
            ls=a+1+len(text[a+1:b])-len(text[a+1:b].lstrip())
            vs=b+1+len(tail)-len(tail.lstrip());item=tail.strip()
            attributes.append({'label':marker,'value':item,'label_span':{'start':ls,'end':ls+len(marker)},
                'value_span':{'start':vs,'end':vs+len(item)},'container_span':{'start':a,'end':stop}})
            continue
        if tail.strip():return result
        begin=a+1
        for match in re.finditer(r'[^,，;；]+',text[a+1:b]):
            segment=match.group();offset=begin+match.start()
            pair=re.fullmatch(r'\s*([^:：()（）\n]{1,40}?)\s*[:：]\s*([^:：]+?)\s*',segment)
            if pair is None or not any(c.isalpha() for c in pair[1]):return result
            label=pair[1].strip();item=pair[2].strip()
            if not label or not item:return result
            ls=offset+pair.start(1)+len(pair[1])-len(pair[1].lstrip())
            vs=offset+pair.start(2)+len(pair[2])-len(pair[2].lstrip())
            attributes.append({'label':label,'value':item,
                'label_span':{'start':ls,'end':ls+len(label)},
                'value_span':{'start':vs,'end':vs+len(item)},
                'container_span':{'start':a,'end':b+1}})
        if not text[a+1:b].strip() or text[a+1:b].strip()[0] in ',，;；':return result
    if not attributes:return result
    first=len(text)-len(text.lstrip())
    result.update(primary=primary,primary_span={'start':first,'end':first+len(primary)},
                  attributes=attributes,kind='primary_with_named_attributes')
    return result


def primary(value):
    return analyze(value)['primary']


def at_top_level(text,start,position):
    """An annotation's key is not a new sibling field boundary."""
    stack=[];pairs={')':'(', '）':'（'}
    for char in text[start:position]:
        if char in '(（':stack.append(char)
        elif char in ')）':
            if not stack or stack.pop()!=pairs[char]:return False
    return not stack
