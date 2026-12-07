import { list, row, rows, str, type Row } from './resultAdapter';

const invalidObservation = (o: Row) => list(o.issues).some(issue => typeof issue === 'string' && issue.startsWith('outside_declared_'));
const pageOf = (o: Row) => Number(o.image_index);
const hasValue = (o: Row) => typeof o.value === 'boolean' || str(o.value_original) !== '';

// A merged, conflicting policy slot is an audit result, not a value for every
// uploaded image. Build a read-only page view from persisted source identities.
// No OCR is rerun and the committed result/verification decision is untouched.
export function commercialPageScope(business: unknown, selectedPage: number): { payload: Row; scoped: boolean } {
  const payload = row(business), pages = rows(row(payload.document).pages);
  const observations = rows(payload.observations);
  const numbers = observations.filter(o => o.key === 'policy_number' && str(o.value_original) && !invalidObservation(o));
  const identities = new Map<number, Set<string>>();
  for (const o of numbers) {
    const values = identities.get(pageOf(o)) || new Set<string>();
    values.add(str(o.value_original).normalize('NFKC').replace(/\s/g, '').toUpperCase());
    identities.set(pageOf(o), values);
  }
  const identitySets = [...identities.values()];
  const differentPolicies = identitySets.some((a, i) => identitySets.slice(i + 1).some(b => ![...a].some(value => b.has(value))));
  const mixed = row(payload.assessments).policy_identity_status === 'mismatch' || differentPolicies;
  if (!mixed || pages.length < 2) return { payload, scoped: false };

  const current = observations.filter(o => pageOf(o) === selectedPage && !invalidObservation(o));
  const registry = new Map(rows(payload.evidence).map(e => [str(e.evidence_id), e]));
  const localRefs = (refs: unknown) => rows(refs).filter(ref => Number(registry.get(str(ref.evidence_id))?.page_number) === selectedPage);
  const standards: Row[] = rows(payload.standard_fields).flatMap(slot => {
    if (slot.key === 'has_insurer_seal' || slot.key === 'insurer_seal_text') return [];
    const observed = current.filter(o => o.key === slot.key);
    const linked = new Set(list(slot.source_observation_ids));
    const revisions = observed.filter(o => linked.has(o.observation_id) && list(o.issues).includes('source_backed_revision'));
    const effective = revisions.length ? revisions : observed;
    const refs = rows(slot.evidence_refs);
    // A projected correction is usable here only if all its cited sources
    // belong to this page. Never copy an unscoped/global value to a page.
    const exclusivelyLocal = refs.length > 0 && localRefs(refs).length === refs.length;
    if (exclusivelyLocal && hasValue(slot) && slot.value_status !== 'conflict') return [{ ...slot, candidates: effective }];
    if (!effective.length) return [];
    const values = new Map<string, Row>();
    for (const o of effective) values.set(`${o.value_status}/${str(o.value_original)}`, o);
    const unique = [...values.values()], single = unique.length === 1 ? unique[0] : null;
    return [{ ...slot, value: single?.value_original ?? null, value_original: single?.value_original ?? '',
      value_normalized: null, value_status: single?.value_status ?? 'conflict',
      processing_status: single?.processing_status ?? 'needs_review',
      source_observation_ids: effective.map(o => o.observation_id),
      evidence_refs: effective.flatMap(o => localRefs(o.evidence_refs)), candidates: effective }];
  });
  const seals = rows(row(payload.seal_information).observations).filter(o => pageOf(o) === selectedPage);
  for (const slot of rows(payload.standard_fields).filter(s => s.key === 'has_insurer_seal' || s.key === 'insurer_seal_text')) {
    const candidates = seals.map(o => ({ ...o, value: slot.key === 'has_insurer_seal' ? o.present : o.text,
      value_original: slot.key === 'has_insurer_seal' ? '' : str(o.text) }));
    const values = [...new Set(candidates.map(o => o.value).filter(v => v !== null && v !== undefined && v !== ''))];
    standards.push({ ...slot, value: values.length === 1 ? values[0] : null,
      value_original: values.length === 1 && typeof values[0] === 'string' ? values[0] : '',
      value_status: values.length === 1 ? 'present' : values.length > 1 ? 'conflict' : 'unresolved',
      value_normalized: null, candidates, source_observation_ids: [], evidence_refs: seals.flatMap(o => localRefs(o.evidence_refs)) });
  }
  const fragments = rows(row(payload.special_agreements).fragments).filter(o => pageOf(o) === selectedPage);
  return { scoped: true, payload: { ...payload,
    document: { ...row(payload.document), pages: pages.filter(p => pageOf(p) === selectedPage), page_count: 1 },
    standard_fields: standards, observations: current,
    insurance_items: rows(payload.insurance_items).filter(o => pageOf(o) === selectedPage),
    extra_fields: rows(payload.extra_fields).filter(o => pageOf(o) === selectedPage),
    special_agreements: { ...row(payload.special_agreements), fragments, text: fragments.map(f => str(f.text)).join('\n') },
    seal_information: { ...row(payload.seal_information), observations: seals },
  } };
}
