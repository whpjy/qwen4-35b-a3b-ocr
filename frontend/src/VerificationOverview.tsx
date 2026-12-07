import styles from './harness.module.css';

export type VerificationReport = {
  output_status?: 'complete'|'partial'|'failed';
  elapsed_seconds?: number;
  source_fallback?: {mode?:string;timeout_events?:unknown[]};
  verification_counts?: Record<string,number>;
  stages: {stage?:number;name?:string;elapsed_seconds?:number;passed?:number;changed?:number}[];
  errors?: {stage:string;arguments?:{model?:string;asset_id?:string};error:string}[];
  field_results?: {id:string;key:string;initial_value:string;value:string;status:string;passed_stage?:number;reason?:string}[];
};

const MODELS:Record<string,string>={pp_ocr:'PP-OCR',hunyuan_ocr:'混元 OCR',qwen:'Qwen'};
const STAGES=['独立识别','原文交叉校验','局部裁剪复核','视觉专项复核'];
export default function VerificationOverview({report,pages,onErrors}:{report:VerificationReport;pages:number;onErrors:()=>void}) {
  const fallback=report.source_fallback?.mode==='pp_ocr_and_qwen';
  const errors=report.errors??[];
  return <section className={styles.verificationOverview} aria-label="识别质量与耗时">
    <div className={styles.overviewTop}><strong>{fallback?'PP-OCR＋Qwen 降级兜底':report.output_status==='partial'?'部分完成，需检查异常':report.output_status==='complete'?'识别已完成':'三模型正在交叉校验'}</strong>
      <span>{pages} 页材料</span></div>
    <div className={styles.metricGrid}>
      <div><strong>{report.elapsed_seconds===undefined?'—':report.elapsed_seconds.toFixed(1)}<small> 秒</small></strong><span>整单耗时</span></div>
      <div><strong>{report.verification_counts?.verified??'—'}</strong><span>一致性通过</span></div>
      <div><strong>{report.verification_counts?.needs_review??'—'}</strong><span>待复核</span></div>
      <button onClick={onErrors} aria-label="查看异常调用"><strong>{errors.length}</strong><span>异常调用 ↗</span></button>
    </div>
    <div className={styles.stageGrid}>{STAGES.map((name,i)=>{
      const stage=report.stages.find(s=>s.stage===i+1)??report.stages[i];
      return <div key={name}><span>{i+1}. {name}</span><b>{stage?.elapsed_seconds!==undefined?`${stage.elapsed_seconds.toFixed(1)}s`:stage?'进行中':'待开始'}</b></div>;
    })}</div>
    {fallback&&<p className={styles.fallbackNote}>混元超时后使用 PP-OCR 与 Qwen 核验；冲突字段保留待复核。</p>}
    {!!errors.length&&<details className={styles.failureList}><summary>查看 {errors.length} 条异常记录</summary>{errors.map((e,i)=><p key={i}><b>{MODELS[e.arguments?.model??'']??e.stage} · {e.arguments?.asset_id??'本次调用'}</b><span>{e.error}</span></p>)}</details>}
    <small className={styles.metricNotice}>一致性通过不等于人工准确率；未校验字段仍需检查。</small>
  </section>;
}
