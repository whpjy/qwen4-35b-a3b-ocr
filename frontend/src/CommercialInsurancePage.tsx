import { useEffect, useMemo, useRef, useState, type DragEvent } from 'react';
import { API_BASE_URL, apiNetworkError } from './api';
import { commercialSections } from './commercialResult';
import { commercialPageScope } from './commercialPageScope';
import { CommercialFields } from './CommercialFields';
import { label, row, str } from './resultAdapter';
import type { VerificationReport } from './VerificationOverview';
import s from './commercialInsurance.module.css';

type Session = { id: string; title: string; document: string; status: string; created_at: number | string; error?: string };
type Asset = { asset_id: string; url: string; parent_asset_id?: string; image_index?: number; source_page?: number };
type Detail = Session & { assets: Asset[]; result?: { business_result?: unknown; fields?: unknown }; verification?: VerificationReport };
type Preview = { id: string; url: string; name: string; pdf?: boolean };
const terminal = new Set(['completed', 'failed', 'cancelled', 'interrupted']);
const url = (path: string) => `${API_BASE_URL}${path}`;
const sessionUrl = (id: string) => `/api/v1/ocr/sessions/${encodeURIComponent(id)}`;
const statusName = (status: string) => ({ completed: '已完成', failed: '识别失败', cancelled: '已停止', interrupted: '已中断' })[status] || '识别中';
const sessionDate = (value: number | string) => new Date(typeof value === 'number' ? value * 1000 : value);
class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url(path), init);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new ApiError(typeof body.detail === 'string' ? body.detail : `请求失败（${response.status}）`, response.status);
  }
  return response.json();
}

export default function CommercialInsurancePage() {
  const [sessionId, setSessionId] = useState(() => new URLSearchParams(window.location.search).get('session') || '');
  const [detail, setDetail] = useState<Detail | null>(null);
  const [history, setHistory] = useState<Session[]>([]);
  const [showHistory, setShowHistory] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [posting, setPosting] = useState(false);
  const [loading, setLoading] = useState(!!sessionId);
  const [error, setError] = useState('');
  const [pollError, setPollError] = useState('');
  const [available, setAvailable] = useState(true);
  const [limits, setLimits] = useState({ max_pages: 5, max_upload_bytes: 20 * 1024 * 1024 });
  const [activePage, setActivePage] = useState('');
  const [zoom, setZoom] = useState(100);
  const [search, setSearch] = useState('');
  const [dragging, setDragging] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [localPreviews, setLocalPreviews] = useState<Preview[]>([]);
  const fileInput = useRef<HTMLInputElement>(null);
  const busy = !!detail && !terminal.has(detail.status);
  const locked = posting || busy || loading;

  const refreshHistory = () => request<{ sessions: Session[] }>('/api/v1/ocr/sessions')
    .then(data => setHistory(data.sessions.filter(item => item.document === 'commercial_insurance')));
  useEffect(() => {
    document.title = '商业险识别';
    request<{ available: boolean; error?: string; upload_limits: typeof limits }>('/api/v1/ocr/options')
      .then(data => { setAvailable(data.available); if (data.upload_limits) setLimits(data.upload_limits); if (!data.available) setError(data.error || '识别服务尚未就绪'); })
      .catch(e => setError(apiNetworkError(e, '读取服务配置失败')));
    refreshHistory().catch(() => {});
    const onPop = () => { setDetail(null); setFiles([]); setSessionId(new URLSearchParams(window.location.search).get('session') || ''); };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  useEffect(() => {
    const previews = files.map((file, i) => ({ id: `local${i}`, url: URL.createObjectURL(file), name: file.name, pdf: file.type === 'application/pdf' || /\.pdf$/i.test(file.name) }));
    setLocalPreviews(previews);
    return () => previews.forEach(p => URL.revokeObjectURL(p.url));
  }, [files]);

  useEffect(() => {
    if (!sessionId) { setLoading(false); return; }
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    setLoading(true);
    const poll = async () => {
      let again = true;
      try {
        const data = await request<Detail>(sessionUrl(sessionId), { signal: controller.signal });
        if (cancelled) return;
        if (data.document !== 'commercial_insurance') { setError('此记录不是商业险保单，请从详细工作台查看。'); again = false; setDetail(null); }
        else {
          setDetail(data); setPollError('');
          again = !terminal.has(data.status);
          if (!again) refreshHistory().catch(() => {});
        }
      } catch (e) {
        if (cancelled) return;
        again = !(e instanceof ApiError && e.status >= 400 && e.status < 500 && e.status !== 429);
        setPollError(`${apiNetworkError(e, '读取识别进度失败')}${again ? '，正在重试。' : '，请重新选择历史记录或上传保单。'}`);
      } finally {
        if (!cancelled) { setLoading(false); if (again) timer = setTimeout(poll, 1600); }
      }
    };
    poll();
    return () => { cancelled = true; controller.abort(); clearTimeout(timer); };
  }, [sessionId]);

  useEffect(() => {
    if (!busy || !detail) return;
    const tick = () => setElapsed(Math.max(0, Math.floor((Date.now() - sessionDate(detail.created_at).getTime()) / 1000)));
    tick(); const timer = setInterval(tick, 1000); return () => clearInterval(timer);
  }, [busy, detail?.created_at]);

  const originalAssets = detail?.assets.filter(a => !a.parent_asset_id) || [];
  const previews: Preview[] = originalAssets.length ? originalAssets.map((a, i) => ({ id: a.asset_id, url: url(a.url), name: `第 ${i + 1} 页` })) : localPreviews;
  const preview = previews.find(p => p.id === activePage) || previews[0];
  const currentAsset = originalAssets.find(a => a.asset_id === preview?.id);
  const currentPage = currentAsset?.image_index || currentAsset?.source_page || 1;
  const pageView = useMemo(() => commercialPageScope(detail?.result?.business_result, currentPage), [detail?.result, currentPage]);
  const sections = useMemo(() => commercialSections(pageView.payload, detail?.result?.fields), [pageView, detail?.result]);
  const allFields = sections.flatMap(section => section.groups.flatMap(group => group.fields));
  const hasResult = !!detail?.result;
  const report = detail?.verification;
  const fallback = report?.source_fallback?.mode === 'pp_ocr_and_qwen';
  const choose = (id: string, preserveFiles = false) => {
    if (id && id === sessionId) { setShowHistory(false); return; }
    setDetail(null); setLoading(!!id); setSessionId(id); setActivePage(''); setSearch(''); setError(''); setPollError(''); setZoom(100); setShowHistory(false);
    if (!preserveFiles) setFiles([]);
    const next = new URL(window.location.href);
    if (id) next.searchParams.set('session', id); else next.searchParams.delete('session');
    window.history.pushState({}, '', next);
  };
  const addFiles = (incoming: File[]) => {
    if (locked) return;
    if (!incoming.every(f => /\.(png|jpe?g|webp|bmp|tiff?|pdf)$/i.test(f.name))) { setError('请上传图片或 PDF 文件。'); return; }
    const next = [...files, ...incoming];
    if (next.length > limits.max_pages) { setError(`一次最多上传 ${limits.max_pages} 个文件，PDF 展开后也不能超过 ${limits.max_pages} 页。`); return; }
    if (next.reduce((n, f) => n + f.size, 0) > limits.max_upload_bytes) { setError(`文件总大小不能超过 ${Math.round(limits.max_upload_bytes / 1024 / 1024)} MB。`); return; }
    setFiles(next); setError(''); setActivePage('');
  };
  const drop = (e: DragEvent) => { e.preventDefault(); setDragging(false); if (!sessionId) addFiles(Array.from(e.dataTransfer.files)); };
  const start = async () => {
    if (!files.length || locked) return;
    setPosting(true); setError('');
    const body = new FormData();
    body.set('document', 'commercial_insurance'); body.set('execution_mode', 'three_model_verification_quick'); body.set('reasoning', 'off');
    files.forEach(file => body.append('files', file));
    try {
      const created = await request<Session>('/api/v1/ocr/sessions', { method: 'POST', body });
      choose(created.id, true); refreshHistory().catch(() => {});
    } catch (e) { setError(apiNetworkError(e, '发起识别失败')); }
    finally { setPosting(false); }
  };
  const cancel = async () => {
    try { await request(`${sessionUrl(sessionId)}/cancel`, { method: 'POST' }); }
    catch (e) { setError(apiNetworkError(e, '停止识别失败')); }
  };

  return <div className={s.page}>
    <header className={s.header}><a href="/commercial-insurance" className={s.brand}><span className={s.brandIcon} aria-hidden="true">保</span><span>商业险识别<small>保单上传与核对</small></span></a>
      <div className={s.headerActions}><a className={s.downloadLink} href="/api-docs" target="_blank" rel="noreferrer">接口说明</a><button className={s.historyButton} aria-expanded={showHistory} onClick={() => { setShowHistory(!showHistory); refreshHistory().catch(e => setError(apiNetworkError(e, '读取历史记录失败'))); }}>历史记录</button>
        <button className={s.primary} disabled={locked} onClick={() => { if (sessionId) choose(''); fileInput.current?.click(); }}>{sessionId ? '＋ 上传新保单' : '＋ 上传保单'}</button></div>
    </header>
    {showHistory && <section className={s.history} aria-label="商业险历史记录"><div className={s.historyTitle}><strong>最近识别</strong><button aria-label="关闭历史记录" onClick={() => setShowHistory(false)}>×</button></div>
      {!history.length && <p>还没有商业险识别记录</p>}{history.map(item => <button className={s.historyItem} key={item.id} onClick={() => choose(item.id)}><span>{item.title}<small>{sessionDate(item.created_at).toLocaleString('zh-CN')}</small></span><span>{statusName(item.status)}</span></button>)}
    </section>}
    <main className={s.main}>
      {(error || pollError) && <div className={s.error} role="alert">{error || pollError}</div>}
        <div className={s.workspace}>
          <section className={s.previewPanel} id="policy-preview" aria-label="保单原图"><div className={s.panelHeading}><h2>保单原图</h2>{preview && <div className={s.zoom}><button aria-label="缩小原图" disabled={zoom <= 100} onClick={() => setZoom(Math.max(100, zoom - 25))}>−</button><span>{zoom}%</span><button aria-label="放大原图" disabled={zoom >= 250} onClick={() => setZoom(Math.min(250, zoom + 25))}>＋</button><a href={preview.url} target="_blank" rel="noreferrer" aria-label="在新窗口打开原图">↗</a></div>}</div>
            <div className={`${s.imageStage} ${dragging ? s.dragging : ''}`} onDragOver={e => { e.preventDefault(); if (!sessionId && !locked) setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={drop}>
              {preview ? preview.pdf ? <object data={preview.url} type="application/pdf" className={s.pdf}><a href={preview.url} target="_blank" rel="noreferrer">打开 PDF 预览</a></object> : <img src={preview.url} alt={preview.name} style={{ width: `${zoom}%` }} /> : !sessionId ? <div className={s.uploadEmpty}>
                <svg width="40" height="44" viewBox="0 0 40 44" fill="none" aria-hidden="true"><path d="M8 2h17l9 9v29H8z" stroke="currentColor" strokeWidth="1.5"/><path d="M25 2v10h9M15 21h12M15 27h12M15 33h8" stroke="currentColor" strokeWidth="1.5"/></svg>
                <h3>上传商业险保单</h3><p>拖入图片或 PDF，或点击选择文件</p><button className={s.primary} disabled={locked} onClick={() => fileInput.current?.click()}>选择文件</button><small>最多 {limits.max_pages} 页 · 合计 {Math.round(limits.max_upload_bytes / 1024 / 1024)} MB</small>
              </div> : <p>正在准备保单预览…</p>}</div>
            <div className={s.pageList}>{previews.map((p, i) => <button key={p.id} className={p.id === preview?.id ? s.selectedPage : ''} aria-pressed={p.id === preview?.id} onClick={() => { setActivePage(p.id); setZoom(100); }}>{p.pdf ? 'PDF' : `第 ${i + 1} 页`}</button>)}
              {!sessionId && <div className={s.uploadActions}><button className={s.secondary} disabled={locked} onClick={() => fileInput.current?.click()}>＋ 添加文件</button><button className={s.primary} disabled={!files.length || locked || !available} onClick={start}>{posting ? '正在上传…' : '开始识别'}</button></div>}
            </div>
            {!sessionId && !!files.length && <div className={s.fileList}>{files.map((file, i) => <div key={i}><span>{file.name}<small>{(file.size / 1024 / 1024).toFixed(1)} MB</small></span><button disabled={locked} aria-label={`移除 ${file.name}`} onClick={() => setFiles(files.filter((_, j) => i !== j))}>×</button></div>)}</div>}
          </section>
          <section className={s.resultPanel} aria-label="商业险识别结果">
            <div className={s.resultHeading}><h2>识别结果</h2>
              <div className={s.resultActions}>{busy ? <span className={s.running} role="status"><i />已用时 {elapsed} 秒</span> : report?.elapsed_seconds !== undefined && <span className={s.timing}>用时 {report.elapsed_seconds.toFixed(1)} 秒</span>}
                {hasResult && <a className={s.downloadLink} href={url(`${sessionUrl(sessionId)}/downloads/result`)} download>下载结果 ↓</a>}</div></div>
              {busy && <div className={s.processing}><div className={s.progressLine} /><p>正在读取保单并交叉核对字段，请稍候。</p><button onClick={cancel}>停止本次识别</button></div>}
              {detail?.error && <p className={s.error} role="alert">{detail.error}</p>}
              {(fallback || report?.output_status === 'partial') && <p className={s.reviewNotice}>{fallback ? '混元超时，已使用 PP-OCR 与 Qwen 继续识别。' : '本次识别有部分步骤未完成，请结合原图核对结果。'}</p>}
              <div className={s.resultSummary}><span>{hasResult ? <>{pageView.scoped ? `第 ${currentPage} 页 · ` : ''}共 <b>{allFields.length}</b> 个字段</> : '全部字段'}</span>{pageView.scoped && <span>按当前原图显示</span>}</div>
              <div className={s.filters}><input aria-label="搜索字段或内容" placeholder="搜索字段或内容" disabled={!hasResult} value={search} onChange={e => setSearch(e.target.value)} /></div>
              {hasResult && <div className={s.fields}><CommercialFields sections={sections} search={search} /></div>}
              {!busy && !hasResult && <div className={s.emptyResult}>{loading ? '正在读取结果…' : sessionId ? '尚无可展示的识别结果，可上传保单重新识别。' : files.length ? '保单已就绪，点击左侧“开始识别”。' : '上传保单后，识别结果将显示在这里。'}</div>}
              {!busy && detail && <details className={s.technical}><summary>查看处理详情</summary><div>{report?.stages.map((stage, i) => <p key={i}><span>{['独立识别', '原文交叉校验', '局部裁剪复核', '视觉复核'][(stage.stage || i + 1) - 1] || '其他处理'}</span><b>{stage.elapsed_seconds?.toFixed(1) ?? '—'} 秒</b></p>)}
                {str(row(row(detail.result?.business_result).document).document_status) && <p>材料处理状态：{label(row(row(detail.result?.business_result).document).document_status)}</p>}
                {import.meta.env.VITE_COMMERCIAL_ONLY !== 'true' && <a href={`/harness?session=${encodeURIComponent(sessionId)}`} target="_blank" rel="noreferrer">打开完整分析过程 ↗</a>}{report && <a href={url(`${sessionUrl(sessionId)}/downloads/verification`)}>下载校验报告</a>}</div></details>}
          </section>
        </div>
      <input ref={fileInput} hidden type="file" multiple accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff,application/pdf" onChange={e => { addFiles(Array.from(e.target.files || [])); e.target.value = ''; }} />
      <footer className={s.footer}><span>商业险专用工作台</span><span>三模型校验 · 保留原文与来源依据</span></footer>
    </main>
  </div>;
}
