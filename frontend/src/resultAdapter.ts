import businessLicense from "../../config/field_schemas/business_license.json" with { type: "json" };
import certificate from "../../config/field_schemas/vehicle_certificate.json" with { type: "json" };
import invoice from "../../config/field_schemas/vehicle_invoice.json" with { type: "json" };
import registration from "../../config/field_schemas/registration_certificate.json" with { type: "json" };
import commercial from "../../config/field_schemas/commercial_insurance.json" with { type: "json" };
import compulsory from "../../config/field_schemas/compulsory_insurance.json" with { type: "json" };

export type Row = Record<string, unknown>;
export type Definition = { key: string; label: string; ordinal: number; group_id?: string | null; components?: { key: string; label: string }[] };
export type Schema = { schema_id: string; fields: Definition[]; groups?: { group_id: string; label: string; ordinal: number }[] };
export const SCHEMAS: Record<string, Schema> = { business_license: businessLicense, vehicle_certificate: certificate,
  vehicle_invoice: invoice, registration_certificate: registration, commercial_insurance: commercial, compulsory_insurance: compulsory };
export const MATERIAL_NAMES: Record<string, string> = { business_license: "营业执照", vehicle_certificate: "机动车合格证", vehicle_invoice: "机动车销售统一发票",
  registration_certificate: "机动车登记证", commercial_insurance: "商业险", compulsory_insurance: "交强险" };
export const row = (value: unknown): Row => value !== null && typeof value === "object" && !Array.isArray(value) ? value as Row : {};
export const rows = (value: unknown): Row[] => Array.isArray(value) ? value.map(row) : [];
export const list = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
export const str = (value: unknown) => typeof value === "string" ? value : "";

const LABELS: Record<string, string> = {
  resolved: "已处理", needs_review: "待复核", not_extracted: "未提取", incomplete: "处理不完整", present: "有原文", blank: "票面空白", dash: "票面横线",
  unreadable: "无法辨认", not_present: "材料未出现", conflict: "存在冲突", unknown: "未知", completed: "处理完成", completed_with_warnings: "完成但有待核查项",
  consistent: "一致", inconsistent: "不一致", mismatch: "不匹配", partial_verified: "部分核验", insufficient_evidence: "证据不足", pending_review: "待复核",
  found: "发现负面信息", not_found_in_supplied_materials: "所供材料中未发现", inconclusive: "尚不能确定", not_proven: "尚未证实",
  not_configured: "未配置判断标准", not_checked: "未核验", compliant: "符合已配置标准", non_compliant: "不符合已配置标准", complete: "完整",
  valid: "核验时有效", expired: "核验时已过期", not_yet_effective: "核验时尚未生效", confirmed: "已核验", model_reading: "模型读取，未经人工核验",
  read: "已读取", absent: "未出现", missing: "缺页", ocr_failed: "文字识别失败", success: "成功", failed: "失败", not_applicable: "不适用",
  not_printed: "未印制编号", single_number_observed: "观察到一个保单号", not_required: "无需附件", not_found_in_supplied_pages: "所供页面未发现",
  reference_only: "仅引用附件", attachment: "附件", policy_text: "保单正文", main: "主险", additional: "附加险", service: "服务",
  transfer: "转移登记", change: "变更登记", mortgage: "抵押登记", mortgage_release: "解除抵押", pledge: "质押备案", pledge_release: "解除质押",
  seizure: "查封", seizure_release: "解除查封", deregistration: "注销登记", other: "其他", policy: "保单", continuation: "续页", terms: "条款", mark: "标志",
  explicit_none: "明确无特别约定", attachment_required_or_unverified: "需附件或尚未核实", date: "日期精度", time: "时间精度",
  exclusive: "不含结束时刻", insurance_start_time: "保险起始时间", verification_time: "核验时间", minimum: "不低于标准", exact: "与标准一致",
  net_plus_vat_equals_total: "不含税金额与税额合计校验", vat_rate_consistency: "税率与税额校验",
  not_verified: "未经准确性核验", supported: "有证据支持", uncertain: "读取不确定", commercial_to_noncommercial: "营运转非营运记录",
  release_record: "解除记录", observed_record_current_status_not_proven: "观察到历史记录，当前状态尚未证实", qwen_image_review: "Qwen 原图读取",
  no_standard: "未配置标准", source_processing_incomplete: "来源处理不完整",
};
const REASONS: Record<string, string> = {
  no_supported_observation: "尚无证据支持的读取", conflicting_observations: "不同证据读取不一致", source_processing_incomplete: "来源处理尚未完成",
  requires_image_review: "需要原图复核", association_geometry_unverified: "标签和值的空间对应关系尚未验证", uncertain_observation: "存在不确定读取",
  conflicting_row_readings: "同一记录存在不同读取", component_from_explicit_label_order: "依据原文标签顺序拆分子项",
  verification_time_not_supplied: "未提供核验时间", no_unique_applicable_standard: "无法确定唯一适用标准", unreliable_or_incomplete_limits: "责任限额不完整或不可靠",
  missing_unreliable_or_conflicting_amount: "金额缺失、不可靠或存在冲突", insufficient_evidence_for_organization_match: "机构名称匹配证据不足",
  literal_name_supported: "原文机构名称有证据支持", missing_or_unreliable_amount: "金额缺失或不可靠", invalid_rate: "税率格式无法验证",
  non_numeric_rate: "原文为非数值税率", missing_or_unreliable_rate: "税率缺失或不可靠", invoice_amounts_inconsistent: "发票金额关系不一致",
  invoice_rate_amount_inconsistent: "发票税率与税额不一致", conflicting_seal_readings: "印章读取存在冲突", conflicting_readings: "不同来源读取冲突",
};
export function label(value: unknown, kind?: string): string {
  if (value === null || value === undefined || value === "") return "未提供";
  if (typeof value === "boolean") return value ? "是" : "否";
  if (typeof value === "number") return String(value);
  const text = String(value);
  return SCHEMAS[kind ?? ""]?.fields.find(f => f.key === text)?.label ?? LABELS[text] ?? REASONS[text] ?? text;
}
export function issue(value: unknown, kind?: string): string {
  const text = str(value);
  if (text.startsWith("initial_model_paths_failed:")) return "首轮模型路径未完成："+text.slice(text.indexOf(":")+1);
  return label(value, kind);
}

export type EvidenceLink = { id: string; runId: string; assetId: string; page?: unknown; quote: string; role: string; bbox: unknown };
export type FieldView = { id: string; key: string; label: string; group: string; ordinal: number; value: string; normalized: string;
  processing: string; valueStatus: string; review: boolean; issues: string[]; components: FieldView[]; candidates: Row[];
  evidence: EvidenceLink[]; original: Row };
export type FieldGroupView = { id: string; label: string; fields: FieldView[] };
export type PolicyView = { id: string; label: string; groups: FieldGroupView[]; assessments: Row };

export function evidenceLinks(refs: unknown, payload: Row, available: string[]): EvidenceLink[] {
  const registry = new Map(rows(payload.evidence).map(e => [str(e.evidence_id), e]));
  return rows(refs).map(ref => {
    const id = str(ref.evidence_id), native = registry.get(id) ?? {}, span = row(ref.text_span);
    // Python evidence offsets count Unicode code points, not UTF-16 units.
    const quote = str(ref.text_exact) || (typeof span.start === "number" && typeof span.end === "number"
      ? Array.from(str(native.text)).slice(span.start, span.end).join("") : str(native.text));
    const source = str(native.source_run_id) || id.match(/^(e\d{4})(?:_|$)/)?.[1] || id;
    return { id, runId: available.includes(source) ? source : "", assetId: str(native.asset_id), page: native.page_number,
      quote, role: ref.role === "label" ? "标签" : "值", bbox: native.bbox };
  }).filter((ref, i, all) => all.findIndex(e => e.id === ref.id && e.quote === ref.quote && e.role === ref.role) === i);
}

function toField(data: Row, definition: Definition | undefined, kind: string, payload: Row, available: string[], id: string): FieldView {
  const key = str(data.key) || str(data.canonical_key) || definition?.key || id;
  const processing = str(data.processing_status) || (["accepted","not_present"].includes(str(data.status)) ? "resolved" : ["needs_review","unreadable"].includes(str(data.status)) ? "needs_review" : "not_extracted");
  const valueStatus = str(data.value_status) || (["not_present","unreadable"].includes(str(data.status)) ? str(data.status) : "");
  // Commercial seal-presence fields intentionally have an empty original text
  // and a separate boolean value. False must not disappear into an empty slot.
  const original = typeof data.value === "boolean" ? data.value : data.value_original ?? data.value;
  const value = typeof original === "boolean" ? original ? "是" : "否" : original == null ? "" : String(original);
  const sourceIds = new Set([...list(data.source_field_ids),...list(data.source_observation_ids)].filter(v => typeof v === "string"));
  const sourceRows = [...rows(payload.fields),...rows(payload.source_fields),...rows(payload.observations)];
  const nativeCandidates = sourceRows.filter((f,i) => {
    const id = str(f.field_id) || str(f.observation_id);
    return sourceIds.has(id) && sourceRows.findIndex(other => (str(other.field_id) || str(other.observation_id)) === id) === i;
  });
  const candidates = rows(data.candidates).length ? rows(data.candidates) : nativeCandidates;
  const view: FieldView = { id, key, label: definition?.label || str(data.label) || str(data.label_original) || key,
    group: str(data.group_id) || definition?.group_id || "", ordinal: Number(data.ordinal ?? definition?.ordinal ?? 999), value,
    normalized: str(data.value_normalized), processing, valueStatus,
    review: processing !== "resolved" || data.review_required === true || ["conflict", "unreadable"].includes(valueStatus),
    issues: list(data.issues ?? data.validation_issues).map(v => issue(v,kind)), components: [], candidates,
    evidence: evidenceLinks([...list(data.evidence_refs),...list(data.corroborating_evidence_refs)],payload,available), original: data };
  // Old results may only expose run evidence IDs; do not interpret native IDs as API IDs.
  if (!view.evidence.length) view.evidence = list(data.evidence_ids).filter(v => typeof v === "string").map(v => ({ id: String(v), runId: available.includes(String(v)) ? String(v) : "", assetId: "", quote: "", role: "依据", bbox: null }));
  view.components = rows(data.components).map((c,i) => toField(c,definition?.components?.find(d => d.key === c.key) as Definition | undefined,kind,payload,available,`${id}/component${i}`));
  return view;
}

function makeGroups(data: Row[], kind: string, definitions: unknown, payload: Row, available: string[], prefix: string): FieldGroupView[] {
  const schema = SCHEMAS[kind];
  const fields = data.map((f,i) => toField(f,schema?.fields.find(d => d.key === f.key || d.key === f.canonical_key),kind,payload,available,`${prefix}/field${i}`)).sort((a,b) => a.ordinal-b.ordinal);
  const supplied = rows(definitions);
  const groups = supplied.length ? supplied : schema?.groups ?? [];
  const ids = [...new Set([...groups.map(g => str(g.group_id)), ...fields.map(f => f.group)])];
  return ids.map(id => ({ id, label: str(groups.find(g => g.group_id === id)?.label) || "基本字段", fields: fields.filter(f => f.group === id) })).filter(g => g.fields.length);
}

export type ResultView = { kind: string; payload: Row; policies: PolicyView[]; count: number; reviewCount: number; expectedCount: number; hasBusiness: boolean };
export function adaptResult(kind: string, business: unknown, legacyFields: unknown = {}, available: string[] = []): ResultView {
  const payload = row(business), schema = SCHEMAS[kind];
  const hasBusiness = Object.keys(payload).length > 0;
  let policies: PolicyView[];
  if (Array.isArray(payload.policies)) {
    policies = rows(payload.policies).map((p,i) => {
      const groups = rows(p.field_groups);
      const number = groups.flatMap(g => rows(g.fields)).find(f => f.key === "policy_number");
      return { id: `policy${i}`, label: `保单 ${i+1}${number?.value_original ? ` · ${number.value_original}` : " · 保单号未确认"}`,
        groups: makeGroups(groups.flatMap(g => rows(g.fields)),kind,groups,payload,available,`policy${i}`), assessments: row(p.assessments) };
    });
  } else {
    const native = rows(payload.fixed_fields ?? payload.standard_fields);
    const legacy = Object.entries(row(legacyFields)).map(([key,value]) => ({...row(value),key}));
    const data = native.length ? native : legacy;
    policies = [{ id: "document", label: MATERIAL_NAMES[kind] || "材料结果", groups: makeGroups(data,kind,payload.field_groups,payload,available,"document"), assessments: row(payload.assessments) }];
  }
  const fields = policies.flatMap(p => p.groups.flatMap(g => g.fields));
  return { kind, payload, policies, count: fields.length, reviewCount: fields.filter(f => f.review).length, expectedCount: schema?.fields.length ?? fields.length, hasBusiness };
}

export function schemaLabels(kind: string, keys: string[]): string[] {
  return keys.map(key => SCHEMAS[kind]?.fields.find(f => f.key === key)?.label || key);
}
