"""Literal label compatibility shared by verification and business projection."""
from functools import lru_cache
import re
import unicodedata
import json
from pathlib import Path


def canonical_identity(value):
    """Compare a literal identity without whitespace/fullwidth/case noise.

    Preserve all punctuation and every alphanumeric character. This is not
    fuzzy matching and never rewrites the displayed source value.
    """
    return ''.join(unicodedata.normalize('NFKC',str(value)).split()).upper()


def canonical_label(label):
    text = re.sub(r"[\s:：]", "", unicodedata.normalize('NFKC', label))
    text = re.sub(r"^(?:\d+[.、．]|\(\d+\))", "", text)
    # Required-field markers decorate labels only. Never apply this to values.
    text = text.strip('*')
    return re.sub(r"\((?:kg|g|mm|cm|m|人|片|座|千克|公斤|吨|元|万元|%|L|cc|kW|km/h|L/kW)\)$", "", text, flags=re.IGNORECASE).casefold()


@lru_cache(maxsize=4096)
def variants(label):
    text=canonical_label(label)
    parts=re.split(r'[/|、]',text)
    result={text}
    if len(parts)>1 and all(parts):
        result.update(parts)
        # Printed alternatives may share a suffix, e.g. 甲/乙编号. Only
        # aliases explicitly present in the schema can match an expansion.
        last=parts[-1]
        for part in parts[:-1]:
            if len(part)<2:continue
            for size in range(1,min(6,len(last)-1)+1):result.add(part+last[-size:])
    return frozenset(result)


def compatible(label,aliases):
    aliases=expanded_aliases(tuple(aliases))
    if variants(label).intersection(canonical_label(a) for a in aliases):return True
    # Parenthesised synonyms must BOTH be declared for the same field.
    # Qualifiers such as 大写/不含税 are not discarded as formatting.
    pair=re.fullmatch(r'([^()]+)\(([^()]+)\)',canonical_label(label))
    expanded={v for alias in aliases for v in variants(alias)} if pair else ()
    return bool(pair and compatible(pair[1],expanded) and compatible(pair[2],expanded))


@lru_cache(maxsize=1)
def shared_alias_groups():
    path=Path(__file__).resolve().parents[3]/'config/label_aliases.json'
    groups=json.loads(path.read_text(encoding='utf-8'))['groups']
    return tuple(tuple(group) for group in groups)


@lru_cache(maxsize=4096)
def expanded_aliases(aliases):
    result=list(aliases)
    known={v for alias in aliases for v in variants(alias)}
    for group in shared_alias_groups():
        if known.intersection(canonical_label(a) for a in group):result.extend(group)
    return tuple(dict.fromkeys(result))


def schema_compatible(label,definition,schema=None):
    if getattr(definition,'extraction_mode','labeled_value')=='text_fragment' and any(canonical_identity(a) in canonical_identity(label) for a in getattr(definition,'text_anchors',[])):
        return True
    if any(compatible(label, rule.labels) for rule in getattr(definition, 'value_slices', [])):
        return True
    aliases=[definition.label,*definition.aliases]
    if canonical_label(label) in {canonical_label(a) for a in aliases}:return True
    if not compatible(label,aliases):return False
    if schema is not None:
        owners={d.key for d in schema.fields if compatible(label,[d.label,*d.aliases])}
        if owners!={definition.key}:
            role=getattr(definition,'semantic_role','')
            if not role or any(getattr(d,'semantic_role','')!=role for d in schema.fields if d.key in owners):return False
    return True
