import { adaptResult, label, row, rows, str, type FieldGroupView, type FieldView, type Row } from './resultAdapter';

export type CommercialSection = { id: string; title: string; groups: FieldGroupView[] };

// Presentation only: preserve native values, evidence and review states.
export function commercialSections(business: unknown, legacy: unknown = {}): CommercialSection[] {
  const payload = row(business);
  const core = adaptResult('commercial_insurance', business, legacy);
  const dynamic = (values: Row[], prefix: string): FieldView[] => adaptResult('commercial_insurance', {
    ...payload, standard_fields: values.map((f, i) => ({ ...f,
      key: str(f.key) || `${prefix}_${i}`, label: str(f.label_original) || str(f.label) || '未命名字段',
    })), fixed_fields: undefined, policies: undefined,
  }).policies.flatMap(p => p.groups.flatMap(g => g.fields));
  const items = rows(payload.insurance_items).map((item, i) => ({ id: `item${i}`,
    label: str(item.name) || '未命名险种', fields: dynamic(rows(item.attributes), `item${i}`),
  }));
  const agreements = row(payload.special_agreements);
  const fragments = rows(agreements.fragments);
  const agreementRows = fragments.length ? fragments.map((f, i) => ({ ...f, key: `agreement_${i}`,
    label: str(f.title) || `特别约定 ${i + 1}`, value_original: str(f.text),
    processing_status: f.processing_status || 'needs_review',
  })) : str(agreements.text) ? [{ key: 'agreement_text', label: '特别约定', value_original: agreements.text,
    processing_status: agreements.processing_status || 'needs_review', evidence_refs: agreements.evidence_refs }] : [];
  return [
    { id: 'fields', title: '保单信息', groups: core.policies.flatMap(p => p.groups) },
    { id: 'items', title: '险种明细', groups: items },
    { id: 'other', title: '约定与补充', groups: [
      { id: 'agreements', label: '特别约定', fields: dynamic(agreementRows, 'agreement') },
      { id: 'extra', label: '补充信息', fields: dynamic(rows(payload.extra_fields), 'extra') },
    ] },
  ];
}

export function commercialFieldStatus(field: FieldView): string {
  if (field.review) return '待复核';
  if (['not_present', 'blank', 'dash'].includes(field.valueStatus)) return label(field.valueStatus);
  return '已提取';
}

export function commercialFieldValue(field: FieldView): string {
  if (!field.value && field.valueStatus === 'conflict') {
    const values = [...new Set(field.candidates.map(c => typeof c.value === 'boolean' ? label(c.value) : str(c.value_original) || str(c.value)).filter(Boolean))];
    if (values.length) return values.join('\n');
    return '尚未确定';
  }
  if (!field.value && field.valueStatus === 'unresolved') return '尚未确定';
  return field.value || (field.valueStatus ? label(field.valueStatus) : '未识别');
}
