import { BarChart3, Clapperboard, Crosshair, Film, History, Layers3, LoaderCircle, Play, ScanLine, Upload, Video } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { format, joints, labels, loadHistory, models, modelTitle, sampleSource, saveHistory, type Analysis, type Entry, type Model, type Sample, type Selection, type Source } from './data';
import { HistoryPanel, Modal, Results, Samples } from './panels';
import { createClock, Player } from './player';
import { Charts, Formulas } from './trace';
import { ExternalEvaluation } from './evaluation';
import './style.css';

function App() {
  const [tab, setTab] = useState<'analysis' | 'history' | 'evaluation'>('analysis');
  const [catalog, setCatalog] = useState<Sample[]>([]);
  const [source, setSource] = useState<Source | null>(null);
  const [selection, setSelection] = useState<Selection>('velocity_central');
  const [joint, setJoint] = useState(16);
  const [showPose, setShowPose] = useState(true);
  const [chooseSample, setChooseSample] = useState(false);
  const [report, setReport] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState(false);
  const [mediaError, setMediaError] = useState(false);
  const [error, setError] = useState('');
  const [catalogError, setCatalogError] = useState('');
  const [storageError, setStorageError] = useState(false);
  const [entries, setEntries] = useState(loadHistory);
  const [player, setPlayer] = useState(0);
  const [autoplay, setAutoplay] = useState(false);
  const [clock] = useState(createClock);
  const fileInput = useRef<HTMLInputElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const request = useRef<AbortController | null>(null);
  const currentSource = useRef<Source | null>(null);
  const active = useRef<Selection>('velocity_central');

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/samples', { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error('Catalog unavailable'); return response.json() as Promise<Sample[]>; })
      .then(samples => {
        setCatalog(samples);
        if (!currentSource.current && samples[0]) {
          currentSource.current = sampleSource(samples[0]);
          setSource(currentSource.current);
        }
      }).catch(error => { if (error.name !== 'AbortError') setCatalogError('Không kết nối được với danh mục clip mẫu.'); });
    return () => { controller.abort(); request.current?.abort(); };
  }, []);
  useEffect(() => () => { if (source?.file) URL.revokeObjectURL(source.url); }, [source]);
  useEffect(() => setStorageError(!saveHistory(entries)), [entries]);

  function resetAnalysis() {
    request.current?.abort();
    request.current = null;
    setReport(null);
    setError('');
    setBusy(false);
  }
  function useSource(value: Source, replay = false) {
    resetAnalysis();
    video.current?.pause();
    clock.set(0);
    currentSource.current = value;
    setSource(value);
    setMediaError(false);
    setChooseSample(false);
    setAutoplay(replay);
    setPlayer(n => n + 1);
  }
  function changeSelection(value: Selection) {
    if (value === selection) return;
    resetAnalysis();
    setSelection(value);
    if (value !== 'all') active.current = value;
  }
  function upload(file?: File) {
    if (!file) return;
    if (!/\.(mp4|m4v|mov|webm)$/i.test(file.name) || !file.size || file.size > 50 * 1024 * 1024) {
      setError('Chọn video MP4, M4V, MOV hoặc WebM không rỗng, tối đa 50 MB.');
      return;
    }
    useSource({ name: file.name, url: URL.createObjectURL(file), file });
  }
  function seek(time: number) {
    const media = video.current;
    if (!media || !Number.isFinite(media.duration)) return;
    media.currentTime = Math.min(media.duration, Math.max(0, time));
    clock.set(media.currentTime);
  }
  async function run() {
    if (!source || busy || mediaError) return;
    resetAnalysis();
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    const form = new FormData();
    form.set('model', selection);
    if (source.sample) form.set('sample', source.sample.id);
    else if (source.file) form.set('video', source.file);
    try {
      const response = await fetch('/api/analyze', { method: 'POST', body: form, signal: controller.signal });
      const payload = await response.json();
      if (!response.ok) throw new Error(typeof payload.detail === 'string' ? payload.detail : 'Không thể phân tích video.');
      if (request.current !== controller) return;
      const data = payload as Analysis;
      setReport(data);
      const { status, selection, duration, elapsed, results, quality } = data;
      setEntries(old => [{
        id: crypto.randomUUID(), name: source.name, date: new Date().toISOString(), sampleId: source.sample?.id,
        report: { status, selection, duration, elapsed, results, quality },
      }, ...old]);
    } catch (err) {
      if (request.current === controller) setError(err instanceof Error && err.message !== 'Failed to fetch' ? err.message : 'Không kết nối được với trình phân tích.');
    } finally {
      if (request.current === controller) { request.current = null; setBusy(false); }
    }
  }

  return <>
    <header className="topbar">
      <nav aria-label="Không gian làm việc">
        <button aria-current={tab === 'analysis' ? 'page' : undefined} onClick={() => setTab('analysis')}><Clapperboard size={18} /> Phân tích video</button>
        <button aria-current={tab === 'evaluation' ? 'page' : undefined} onClick={() => { video.current?.pause(); setTab('evaluation'); }}><BarChart3 size={18} /> Đánh giá ngoài</button>
        <button aria-current={tab === 'history' ? 'page' : undefined} onClick={() => { video.current?.pause(); setTab('history'); }}><History size={18} /> Lịch sử
          {!!entries.length && <span className="count">{entries.length}</span>}</button>
      </nav>
      <span className="top-tag"><i /> Xử lý cục bộ</span>
    </header>
    <main>
      {storageError && <div className="feedback" role="status">Không thể lưu lịch sử trên trình duyệt. Các bản ghi chỉ còn trong phiên hiện tại.</div>}
      <div hidden={tab !== 'analysis'}>
        <div className="page-heading"><div><p className="eyebrow"><ScanLine size={14} /> MediaPipe Pose · 33 mốc</p><h1>Phân tích video</h1></div>
          <span className="quiet-meta"><Layers3 size={15} /> Phân loại toàn clip</span></div>
        <div className="toolbar">
          <div className="tool-group">
            <input hidden type="file" accept="video/mp4,video/quicktime,video/webm,.m4v" ref={fileInput}
              onChange={event => { upload(event.currentTarget.files?.[0]); event.currentTarget.value = ''; }} />
            <button className="button" onClick={() => fileInput.current?.click()}><Upload size={17} /> Tải video</button>
            <button className="button" onClick={() => setChooseSample(true)}><Film size={17} /> Chọn clip mẫu</button>
          </div>
          <div className="model-controls">
            <label className="model-select"><span>Mô hình</span><select aria-label="Mô hình" value={selection} onChange={event => changeSelection(event.target.value as Selection)}>
              {(Object.keys(models) as Model[]).map(key => <option key={key} value={key}>{modelTitle(key)}</option>)}
              <option value="all">So sánh 5 mô hình</option>
            </select></label>
            <label className="switch-label compare-switch"><input type="checkbox" checked={selection === 'all'}
              onChange={event => changeSelection(event.target.checked ? 'all' : active.current)} /><span className="switch" /> So sánh 5 mô hình</label>
            <button className="button primary run" onClick={run} disabled={!source || mediaError || busy}>
              {busy ? <LoaderCircle size={17} className="spin" /> : <Play size={17} fill="currentColor" />} {busy ? 'Đang xử lý' : 'Phân tích'}
            </button>
          </div>
        </div>
        {(error || catalogError) && <div className="feedback" role="alert">{error || catalogError}</div>}
        <div className="workspace">
          <div className="analysis-column">
          <section className="panel video-panel" aria-label="Video đầu vào">
            <header className="panel-heading"><span><Video size={18} /><h2>Video đầu vào</h2></span>
              <small>{source?.sample ? 'Clip mẫu' : source ? 'Video tải lên' : 'Chưa chọn clip'}</small></header>
            <Player key={player} source={source} report={report} selected={joint} showPose={showPose} video={video} clock={clock}
              onError={() => setMediaError(true)} autoplay={autoplay} />
            <div className="video-info"><div className="file-name"><strong>{source?.name || '—'}</strong>
              {source?.sample && <small>{source.sample.source} · {format(source.sample.duration, 1)} s
                {source.sample.external && ` · Nhãn gốc: ${labels[source.sample.kind]}`}</small>}</div>
              <label className="switch-label"><input type="checkbox" checked={showPose} onChange={event => setShowPose(event.target.checked)} />
                <span className="switch" /> Khung xương</label>
              <label className="joint-select"><Crosshair size={16} /><select aria-label="Mốc cơ thể" value={joint} onChange={event => setJoint(Number(event.target.value))}>
                {joints.map((name, i) => <option key={name} value={i}>{i} · {name}</option>)}
              </select></label>
            </div>
          </section>
          <div className="chart-column"><Charts report={report} joint={joint} selection={selection} clock={clock} seek={seek} /></div>
          </div>
          <aside className="detail-rail">
            <Results report={report} busy={busy} selection={selection} />
            <Formulas report={report} joint={joint} selection={selection} clock={clock} />
            <section className="panel sample-panel" aria-label="Clip mẫu">
              <header className="panel-heading"><span><Film size={17} /><h2>Clip mẫu</h2></span><small>{catalog.length} clip</small></header>
              <Samples samples={catalog} active={source?.sample?.id} choose={sample => useSource(sampleSource(sample))} />
            </section>
          </aside>
        </div>
      </div>
      {tab === 'history' && <HistoryPanel entries={entries} samples={catalog} remove={id => setEntries(old => old.filter(item => item.id !== id))}
        replay={(sample, value) => { changeSelection(value); useSource(sampleSource(sample), true); setTab('analysis'); }} />}
      {tab === 'evaluation' && <ExternalEvaluation samples={catalog} openClip={sample => {
        changeSelection('all'); useSource(sampleSource(sample)); setTab('analysis');
      }} />}
      {chooseSample && <Modal title="Chọn clip mẫu" close={() => setChooseSample(false)}>
        <Samples samples={catalog} active={source?.sample?.id} choose={sample => useSource(sampleSource(sample))} />
      </Modal>}
    </main>
  </>;
}

createRoot(document.getElementById('root')!).render(<App />);
