import { useState } from "react";
import { evidenceLinks, issue, label, list, MATERIAL_NAMES, row, rows, SCHEMAS, str,
  type EvidenceLink, type FieldView, type Row, type ResultView } from "./resultAdapter";
import styles from "./businessResult.module.css";

type Props = { view: ResultView; availableEvidence: string[]; downloadUrl?: string;
  onEvidence: (id: string) => void; onAsset: (id: string) => void };
type Context = { kind: string; payload: Row; availableEvidence: string[]; onEvidence: Props["onEvidence"]; onAsset: Props["onAsset"] };
const KEYS: Record<string,string> = {
  status: "状态", value: "判断值", reason: "依据", reasons: "判断依据", warnings: "提示", issues: "待核查事项", processing: "处理情况",
  document_status: "材料处理状态", page_count: "上传图像数", page_completeness: "页面完整性", completeness_status: "完整性",
  compared_numbers: "参与比对的证书编号", verified_image_indices: "已核验图像", unverified_image_indices: "尚未核验图像", merged_as_same_certificate: "是否合并为同本证书",
  coverage_standard: "险种标准核验", core_unresolved_keys: "待处理核心字段", policy_identity_status: "保单身份核验", insurance_period: "保险期间核验",
  premium_tax_consistency: "保费与税额合计校验", extraction_audit: "提取完整性", standard_output_count: "已输出标准字段数", core_output_count: "核心字段数",
  insurance_item_count: "险种记录数", extra_field_count: "补充字段数", unresolved_core_keys: "未解决核心字段", coverage_status: "覆盖情况",
  is_compulsory_policy: "是否为交强险保单", policy_validity: "核验时保险效力", liability_limits_completeness: "责任限额完整性", liability_standard: "责任限额标准核验",
  vehicle_vessel_tax_consistency: "车船税合计校验", insurer_seal_presence: "保险人印章有无", seal_organization_consistency: "印章机构与保险人一致性",
  special_agreements_presence: "特别约定有无", unresolved_keys: "未解决字段", verification_time: "核验时间", policy_timezone: "保单时区", end_boundary: "结束时间边界",
  matched_names: "匹配的机构名称", content_status: "内容状态", minimum_amount: "最低保额标准", coverage: "险种", results: "逐项判断", standard: "适用标准",
  applicability_basis: "标准适用依据", required: "要求", source_item_ids: "来源险种记录", source_field_ids: "来源字段", rule: "规则", does_not_verify_individual_amounts: "不代表单项金额已经核实",
  record_id: "登记记录编号", type: "类型", original_text: "原文", registration_date: "登记日期", needs_review: "是否待复核", certificate_group_id: "证书分组",
  source_file: "来源文件", image_index: "上传图像序号", actual_page_number: "证件实际页码", source_file_index: "来源文件序号", source_image_index: "文件内图像序号",
  present: "是否观察到", text: "原文内容", attachment_status: "附件情况", content_completeness: "内容完整性", verification_status: "核验来源",
  recognition_source: "识别来源", model_runs: "模型路径", asset_id: "图像编号", model: "模型", run_id: "执行编号", source_model: "来源模型",
  label_original: "原始标签", value_original: "原文值", value_normalized: "规范值", processing_status: "处理状态", value_status: "值状态", kind: "类别",
  observation_id: "观察编号", date_original: "原始日期", raw_text: "记录原文", original_name: "原始名称", page_number: "页码", record_type: "登记类型",
  source_run_id: "来源执行编号", field_id: "来源字段编号", canonical_key: "字段名称", extraction_status: "提取状态", page_numbers: "来源图像序号",
  extraction_audit_status: "提取审计状态", slot_completeness: "字段位置完整性", accuracy_status: "准确性核验状态", expected_count: "应有字段数",
  output_count: "输出字段数", resolved_count: "已处理字段数", missing_keys: "未提取字段", review_keys: "待复核字段", extraction_status_label: "提取状态",
};
function keyLabel(key: string, kind: string) { return KEYS[key] || label(key,kind); }
function scalar(value: unknown, kind: string) {
  if (value === null || value === undefined || value === "") return "未提供";
  return issue(value,kind);
}
function Notes({ values, kind }: { values: unknown; kind: string }) {
  const items = list(values);
  return items.length ? <ul className={styles.notes}>{items.map((value,i) => <li key={i}>{issue(value,kind)}</li>)}</ul> : null;
}
function Data({ value, kind }: { value: unknown; kind: string }) {
  if (Array.isArray(value)) return value.length ? <div className={styles.dataArray}>{value.map((v,i) => <div key={i}><Data value={v} kind={kind} /></div>)}</div> : <span className={styles.muted}>未提供记录</span>;
  const data = row(value);
  if (Object.keys(data).length) return <dl className={styles.dataList}>{Object.entries(data).filter(([key]) => key !== "evidence_refs" && key !== "corroborating_evidence_refs").map(([key,v]) => <div key={key}><dt>{keyLabel(key,kind)}</dt><dd><Data value={v} kind={kind} /></dd></div>)}</dl>;
  return <span>{value !== null && typeof value === "object" ? "未提供数据" : scalar(value,kind)}</span>;
}
function Evidence({ links, context }: { links: EvidenceLink[]; context: Context }) {
  if (!links.length) return null;
  return <details className={styles.evidence}><summary>查看 {links.length} 条来源依据</summary>{links.map((link,i) => <div className={styles.evidenceRow} key={`${link.id}/${i}`}>
    <small>{link.role}依据 · {link.id}{link.page != null ? ` · 图像 ${link.page}` : ""}</small>
    {link.quote && <blockquote>{link.quote}</blockquote>}
    <div className={styles.actions}>{link.assetId && <button onClick={() => context.onAsset(link.assetId)}>查看对应图像</button>}
      {link.runId && <button onClick={() => context.onEvidence(link.runId)}>打开完整证据</button>}</div>
    {!link.runId && !link.assetId && !link.quote && <p className={styles.muted}>此结果仅提供引用编号，可在执行轨迹中核对来源。</p>}
  </div>)}</details>;
}
function Refs({ value, context }: { value: unknown; context: Context }) {
  return <Evidence links={evidenceLinks(value,context.payload,context.availableEvidence)} context={context} />;
}
function Source({ data }: { data: Row }) {
  const text = [str(data.source_file),data.image_index != null ? `上传图像 ${data.image_index}` : "",data.actual_page_number != null ? `证件第 ${data.actual_page_number} 页` : ""].filter(Boolean).join(" · ");
  return text ? <p className={styles.source}>{text}</p> : null;
}
function Field({ field, context }: { field: FieldView; context: Context }) {
  return <article className={styles.field} data-field-key={field.key}>
    <div className={styles.fieldHeading}><strong>{field.label}</strong><span className={`${styles.badge} ${field.review ? styles.warning : styles.good}`}>{label(field.processing)}</span></div>
    <div className={styles.value}>{field.value || (field.valueStatus ? label(field.valueStatus) : "尚未提取")}</div>
    <div className={styles.fieldMeta}>{field.valueStatus && <span>值状态：{label(field.valueStatus)}</span>}{typeof field.original.value === "boolean" && <span>后端判断值</span>}{field.review && <span>需要复核</span>}</div>
    {field.normalized && field.normalized !== field.value && <p className={styles.normalized}>规范值：{field.normalized}</p>}
    <Notes values={field.issues} kind={context.kind} />
    {field.components.length > 0 && <div className={styles.components}><h5>复合字段子项</h5>{field.components.map(c => <Field key={c.id} field={c} context={context} />)}</div>}
    {!field.components.length && field.original.field_type === "composite" && <p className={styles.muted}>后端未提供可独立核验的子项，保留整项原文。</p>}
    {field.candidates.length > 0 && <details className={styles.candidates}><summary>{field.valueStatus === "conflict" ? "查看冲突候选，未自动择一" : "查看来源读取"}（{field.candidates.length}）</summary>{field.candidates.map((c,i) => <div className={styles.candidate} key={i}>
      <span>{str(c.label_original) || field.label}</span><p>{str(c.value_original) || label(c.value_status)}</p>
      <small>{label(c.extraction_status ?? c.processing_status)} · {label(c.value_status)}</small><Source data={c} /><Notes values={c.validation_issues ?? c.issues} kind={context.kind} /><Refs value={c.evidence_refs} context={context} />
    </div>)}</details>}
    <Evidence links={field.evidence} context={context} />
  </article>;
}
export function Registration({ section, payload, context }: { section: string; payload: Row; context: Context }) {
  if (section === "records") return <section><h3>登记记录</h3><p className={styles.hint}>逐条保留原始登记事项，不以过户日期代替完整记录。</p>{rows(payload.registration_records).map((r,i) => <article className={styles.card} key={str(r.record_id) || i}>
    <h4>{str(r.original_name) || label(r.record_type)} <span className={styles.badge}>{r.needs_review === true ? "待复核" : "已处理"}</span></h4>
    <Source data={r} /><p>登记日期：{str(r.registration_date) || "未提取"}</p>{r.date_original !== r.registration_date && str(r.date_original) && <p>原始日期：{str(r.date_original)}</p>}
    <Data value={r.business_fields} kind={context.kind} /><details><summary>登记原文</summary><p className={styles.longText}>{str(r.raw_text) || "未提供"}</p></details>
    <Notes values={r.issues} kind={context.kind} /><Refs value={r.evidence_refs} context={context} />
  </article>)}{!rows(payload.registration_records).length && <p className={styles.empty}>后端未返回登记记录，不代表确认没有登记历史。</p>}</section>;
  if (section === "pages") return <section><h3>页面情况</h3><p className={styles.hint}>上传图像序号与证件实际页码分别展示。缺页、空白页和识别失败互不替代。</p>{rows(payload.registration_pages).map((p,i) => <article className={styles.card} key={i}>
    <h4>{p.actual_page_number != null ? `证件第 ${p.actual_page_number} 页` : "实际页码未确认"} <span className={styles.badge}>{label(p.status)}</span></h4><Source data={p} />
    <dl className={styles.dataList}><div><dt>视觉情况</dt><dd>{label(p.visual_status)}</dd></div><div><dt>文字识别</dt><dd>{label(p.ocr_status)}</dd></div>
      <div><dt>证书编号</dt><dd>{str(p.certificate_number) || "未提取"}</dd></div><div><dt>编号读取状态</dt><dd>{label(p.number_status)}</dd></div></dl>
    <Notes values={p.issues} kind={context.kind} /><Refs value={[...list(p.evidence_refs),...list(p.number_refs)]} context={context} />
  </article>)}{!rows(payload.registration_pages).length && <p className={styles.empty}>后端尚未返回页面核验结果。</p>}<p className={styles.hint}>整本材料完整性：{label(payload.completeness_status)}</p></section>;
  if (section === "negative") return <section><h3>负面信息</h3><p className={styles.notice}>{label(payload.negative_information_status)}</p><p className={styles.hint}>此处展示所供材料中观察到的记录，不能据此认定车辆当前无查封或无负面历史。</p>{rows(payload.negative_information).map((n,i) => <article className={styles.card} key={i}>
    <h4>{label(n.type)}</h4><Source data={n} /><p>记录状态：{label(n.status)}</p><p>登记日期：{str(n.registration_date) || "未提取"}</p><p className={styles.longText}>{str(n.original_text)}</p><Notes values={n.issues} kind={context.kind} /><Refs value={n.evidence_refs} context={context} />
  </article>)}{!rows(payload.negative_information).length && <p className={styles.empty}>没有返回负面信息条目，结论以以上检索状态为准。</p>}</section>;
  return <section><h3>同本核验</h3><Data value={payload.same_book_check ?? {status:"insufficient_evidence"}} kind={context.kind} /><h4>过户日期记录</h4><Data value={payload.transfer_dates} kind={context.kind} />
    <details className={styles.technical}><summary>核验说明</summary><Notes values={payload.validation_notes} kind={context.kind} /></details></section>;
}

export function Commercial({ section, payload, context }: { section: string; payload: Row; context: Context }) {
  if (section === "items") return <section><h3>险种明细</h3><p className={styles.hint}>保留全部主险、附加险及服务的实际属性，不按固定列截断。</p>{rows(payload.insurance_items).map((item,i) => <article className={styles.card} key={str(item.item_id) || i}>
    <h4>{str(item.name) || "未命名险种"} <span className={styles.badge}>{label(item.category)}</span></h4><Source data={item} />
    {rows(item.attributes).map((a,j) => <div className={styles.attribute} key={j}><strong>{str(a.label_original) || label(a.key,context.kind)}</strong><p>{str(a.value_original) || label(a.value_status)}</p>
      <small>{label(a.processing_status)} · {label(a.value_status)}</small><Notes values={a.issues} kind={context.kind} /><Refs value={a.evidence_refs} context={context} /></div>)}
    <details><summary>险种原文</summary><p className={styles.longText}>{str(item.raw_text)}</p></details><Notes values={item.issues} kind={context.kind} /><Refs value={item.evidence_refs} context={context} />
  </article>)}{!rows(payload.insurance_items).length && <p className={styles.empty}>未返回险种条目，不据此判定未投保。</p>}</section>;
  if (section === "agreements") {
    const a = row(payload.special_agreements), seal = row(payload.seal_information);
    return <section><h3>特别约定与附件</h3><Data value={{present:a.present,attachment_status:a.attachment_status,content_completeness:a.content_completeness}} kind={context.kind} />
      {rows(a.fragments).map((f,i) => <article className={styles.card} key={i}><h4>{str(f.title) || "特别约定"} · {label(f.kind)}</h4><Source data={f} />
        {str(f.attachment_reference) && <p>附件引用：{str(f.attachment_reference)}</p>}<p className={styles.longText}>{str(f.text)}</p><Notes values={f.issues} kind={context.kind} /><Refs value={f.evidence_refs} context={context} /></article>)}
      {!rows(a.fragments).length && <p className={styles.longText}>{str(a.text) || "未返回约定原文；有无约定以判断状态为准。"}</p>}
      <h3>印章信息</h3><Data value={{present:seal.present,text:seal.text,status:seal.status,verification_status:seal.verification_status}} kind={context.kind} />
      {rows(seal.observations).map((o,i) => <article className={styles.card} key={i}><Source data={o} /><p>印章有无：{label(o.present)}</p><p className={styles.longText}>{str(o.text) || "未提取印章文字"}</p><Refs value={o.evidence_refs} context={context} /></article>)}</section>;
  }
  return <section><h3>补充业务字段</h3>{rows(payload.extra_fields).map((f,i) => <article className={styles.card} key={str(f.observation_id) || i}>
    <h4>{str(f.label_original) || "未命名字段"}</h4><p className={styles.longText}>{str(f.value_original) || label(f.value_status)}</p><small>{label(f.processing_status)} · {label(f.value_status)}</small>
    <Source data={f} /><Notes values={f.issues} kind={context.kind} /><Refs value={f.evidence_refs} context={context} /></article>)}{!rows(payload.extra_fields).length && <p className={styles.empty}>未返回补充业务字段。</p>}</section>;
}

export function SchemaCatalog({ kind }: { kind: string }) {
  const schema = SCHEMAS[kind];
  if (!schema) return null;
  return <div className={styles.catalog}><p>{MATERIAL_NAMES[kind]} · 标准字典 {schema.fields.length} 项</p><ol>{schema.fields.map(f => <li key={f.key}>{f.label}{f.components?.length ? `（${f.components.map(c => c.label).join("、")}）` : ""}</li>)}</ol></div>;
}

export default function BusinessResult({ view, availableEvidence, downloadUrl, onEvidence, onAsset }: Props) {
  const [section,setSection] = useState("fields");
  const [search,setSearch] = useState("");
  const [onlyReview,setOnlyReview] = useState(false);
  const {kind,payload} = view;
  const context = {kind,payload,availableEvidence,onEvidence,onAsset};
  const tabs = [["fields","证件字段"],...(kind === "registration_certificate" ? [["records","登记记录"],["sameBook","同本核验"],["pages","页面情况"],["negative","负面信息"]] : []),
    ...(kind === "commercial_insurance" ? [["items","险种明细"],["agreements","约定与印章"],["extra","补充字段"]] : []),["checks","核验结果"]];
  const matches = (field: FieldView) => (!onlyReview || field.review) && (!search || `${field.label} ${field.key} ${field.value} ${field.components.map(c => `${c.label} ${c.value}`).join(" ")}`.toLowerCase().includes(search.toLowerCase()));
  const visibleCount = view.policies.flatMap(p => p.groups.flatMap(g => g.fields)).filter(matches).length;
  return <div className={styles.result}>
    <div className={styles.resultTitle}><div><h2>{MATERIAL_NAMES[kind] || "材料"}结果</h2><p>已保存结果 · {view.count} 个输出字段 · {view.reviewCount} 个需复核</p></div>{downloadUrl && <a href={downloadUrl}>下载完整结果</a>}</div>
    <p className={styles.hint}>结果保存不代表所有字段已确认，也不代表人工准确性验收通过。{kind === "commercial_insurance" ? `标准字典 ${view.expectedCount} 项，展示后端返回的核心及实际观察字段。` : ""}</p>
    {str(row(payload.document).document_status) && <p className={styles.notice}>材料处理状态：{label(row(payload.document).document_status)}</p>}
    {!view.hasBusiness && <p className={styles.notice}>这是历史简化结果，未包含完整证件协议；专项核验信息无法从字段值推断。</p>}
    <nav className={styles.tabs} aria-label="证件结果分类">{tabs.map(([id,title]) => <button key={id} aria-pressed={section === id} className={section === id ? styles.active : ""} onClick={() => setSection(id)}>{title}</button>)}</nav>
    {section === "fields" && <><div className={styles.filters}><input aria-label="搜索证件字段" placeholder="搜索中文字段或原文值" value={search} onChange={e => setSearch(e.target.value)} /><label><input type="checkbox" checked={onlyReview} onChange={e => setOnlyReview(e.target.checked)} />仅看待复核</label></div>
      {kind === "compulsory_insurance" && <p className={styles.hint}>每张保单独立展示 {view.expectedCount} 项标准字段，编号未确认时也不合并。</p>}
      {view.policies.map(policy => <section className={styles.policy} key={policy.id} aria-label={policy.label}>
        {kind === "compulsory_insurance" && <h3>{policy.label}</h3>}{policy.groups.map(group => {
          const fields = group.fields.filter(matches);
          return fields.length ? <section className={styles.group} key={group.id}><h3>{group.label}<small>{fields.length} 项</small></h3>{fields.map(f => <Field key={f.id} field={f} context={context} />)}</section> : null;
        })}</section>)}{!visibleCount && <p className={styles.empty}>{view.count ? "没有符合筛选条件的字段。" : "后端尚未返回可展示的字段，不据此推断票面为空。"}</p>}
    </>}
    {kind === "registration_certificate" && ["records","sameBook","pages","negative"].includes(section) && <Registration section={section} payload={payload} context={context} />}
    {kind === "commercial_insurance" && ["items","agreements","extra"].includes(section) && <Commercial section={section} payload={payload} context={context} />}
    {section === "checks" && <section><h3>程序核验结果</h3><p className={styles.hint}>仅展示后端判断；未配置标准、未提供核验时间均保留原状态。</p>
      {Object.keys(row(payload.fixed_field_audit)).length > 0 && <><h4>字段提取完整性</h4><Data value={payload.fixed_field_audit} kind={kind} /></>}
      {Object.keys(row(payload.assessments)).length > 0 && <Data value={payload.assessments} kind={kind} />}
      {kind === "compulsory_insurance" && view.policies.map(p => <article className={styles.card} key={p.id}><h4>{p.label}</h4><Data value={p.assessments} kind={kind} /></article>)}
      {rows(payload.derived_fields).map((check,i) => <article className={styles.card} key={i}><Data value={check} kind={kind} /></article>)}
      {!Object.keys(row(payload.fixed_field_audit)).length && !Object.keys(row(payload.assessments)).length && !rows(payload.derived_fields).length && <p className={styles.empty}>后端未提供专项核验结果。</p>}
      <Notes values={payload.warnings} kind={kind} />
    </section>}
    <details className={styles.technical}><summary>完整原始结果 JSON</summary><pre>{JSON.stringify(view.hasBusiness ? payload : view.policies.flatMap(p => p.groups.flatMap(g => g.fields.map(f => f.original))),null,2)}</pre></details>
  </div>;
}

