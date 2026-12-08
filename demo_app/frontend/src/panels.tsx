import { Activity, ChartNoAxesColumn, ChevronLeft, ChevronRight, Clock3, FileText, Film, History, ListChecks, LoaderCircle, Play, Search, Trash2, X } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { format, labels, mediaTime, models, modelTitle, outcome, type Entry, type Label, type Sample, type Selection, type Summary } from './data';

export function Badge({ label }: { label: Label }) {
  return <span className={`badge ${label}`}><i />{labels[label]}</span>;
}

export function Samples({ samples, active, choose }: { samples: Sample[]; active?: string; choose: (sample: Sample) => void }) {
  const groups = [...new Set(samples.map(sample => sample.dataset ?? 'Mẫu cơ bản'))];
  return <div className="sample-list">
    {groups.map(group => <section key={group} className="sample-group">
      <h3>{group}</h3>
      {samples.filter(sample => (sample.dataset ?? 'Mẫu cơ bản') === group).map(sample => <button type="button" key={sample.id} className={`sample ${sample.id === active ? 'chosen' : ''}`}
      aria-pressed={sample.id === active} onClick={() => choose(sample)}>
      <span className="sample-preview"><img src={`/samples/${sample.poster}`} alt="" loading="lazy" /><span>{mediaTime(sample.duration)}</span></span>
      <span className="sample-info"><strong>{sample.label}</strong><small>{sample.external ? 'Nhãn gốc: ' : ''}{labels[sample.kind]} · {format(sample.duration, 1)} s</small>
        {sample.condition && <small>{sample.condition}</small>}</span>
      {sample.id === active ? <span className="sample-active" aria-label="Đang chọn" /> : <Play size={15} className="sample-arrow" />}
      </button>)}
    </section>)}
    {!samples.length && <p className="muted">Không có clip mẫu khả dụng.</p>}
  </div>;
}

export function Results({ report, busy = false, selection }: { report: Summary | null; busy?: boolean; selection: Selection }) {
  return <section className="panel results" aria-label="Kết quả toàn clip">
    <header className="panel-heading"><span><ListChecks size={18} /><h2>Kết quả toàn clip</h2></span>
      {report && <Badge label={outcome(report)} />}
      {!report && <small>{selection === 'all' ? '5 mô hình' : '1 mô hình'}</small>}
    </header>
    {busy ? <div className="result-empty" role="status"><span className="state-icon"><LoaderCircle className="spin" size={24} /></span>
      <strong>Đang phân tích video</strong><span>Trích pose và chạy {selection === 'all' ? '5 mô hình' : modelTitle(selection)}</span></div>
    : report ? <>
      <div className="quality">
        <div><span><Activity size={14} /> Khung có pose</span><strong>{format(report.quality.pose_coverage * 100, 1)}%</strong></div>
        <div><span><ChartNoAxesColumn size={14} /> Mốc trực tiếp</span><strong>{report.quality.sampled_frames_with_direct_pose}<small> / 32</small></strong></div>
        <div><span><Clock3 size={14} /> Xử lý</span><strong>{format(report.elapsed)} <small>s</small></strong></div>
      </div>
      {report.status === 'insufficient_pose' ? <p className="pose-warning">Cần pose trực tiếp ở ít nhất 50% số khung và 16/32 mốc đầu vào. Không chạy phân loại cho clip này.</p> :
        <div className="model-results">
          {report.results.map(item => <div className="prediction" key={item.model}>
            <div className="pred-name"><small>{models[item.model].role}</small><strong>{modelTitle(item.model)}</strong>
              <span>{models[item.model].detail}</span></div>
            <div className="pred-score"><small>{item.score_type === 'margin' ? 'Margin' : 'Softmax lớp ngã'}</small>
              <strong>{format(item.score, 4)}</strong><small>Ngưỡng {format(item.threshold)}</small></div>
            {report.results.length > 1 && <Badge label={item.label} />}
          </div>)}
        </div>}
      {report.results.some(item => item.score_type === 'softmax') && <p className="panel-foot">Điểm Softmax chưa hiệu chuẩn{report.selection === 'all' ? ', không cùng thang với margin.' : '.'}</p>}
    </> : <div className="result-empty"><span className="state-icon"><ChartNoAxesColumn size={24} strokeWidth={1.6} /></span>
      <strong>Chưa có kết quả</strong><span>{modelTitle(selection)}</span></div>}
  </section>;
}

export function Modal({ title, close, children, wide = false }: { title: string; close: () => void; children: ReactNode; wide?: boolean }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = dialog.current;
    node?.showModal();
    return () => { node?.close(); };
  }, []);
  return <dialog ref={dialog} className={wide ? 'wide-modal' : ''} aria-label={title} onCancel={event => { event.preventDefault(); close(); }}>
    <header><h2>{title}</h2><button className="icon" aria-label="Đóng" title="Đóng" onClick={close}><X size={18} /></button></header>
    <div className="modal-body">{children}</div>
  </dialog>;
}

const perPage = 8;
export function HistoryPanel({ entries, samples, replay, remove }: {
  entries: Entry[]; samples: Sample[]; replay: (sample: Sample, selection: Selection) => void; remove: (id: string) => void;
}) {
  const [search, setSearch] = useState('');
  const [filterModel, setFilterModel] = useState('');
  const [filterLabel, setFilterLabel] = useState('');
  const [page, setPage] = useState(0);
  const [detail, setDetail] = useState<Entry | null>(null);
  const [confirm, setConfirm] = useState<Entry | null>(null);
  const filtered = entries.filter(entry => entry.name.toLocaleLowerCase('vi').includes(search.trim().toLocaleLowerCase('vi'))
    && (!filterModel || entry.report.selection === filterModel) && (!filterLabel || outcome(entry.report) === filterLabel));
  const pageCount = Math.max(1, Math.ceil(filtered.length / perPage));
  const currentPage = Math.min(page, pageCount - 1);
  const visible = filtered.slice(currentPage * perPage, (currentPage + 1) * perPage);
  return <>
    <div className="page-heading"><div><p className="eyebrow"><History size={14} /> Phiên đã lưu</p><h1>Lịch sử</h1></div>
      <span className="quiet-meta"><i /> Lưu trên trình duyệt</span></div>
    <div className="history-stats">
      <div><span>Tổng bản ghi</span><strong>{entries.length}</strong></div>
      {(['Fall', 'ADL', 'insufficient_pose', 'mixed'] as const).map(label =>
        <div key={label}><Badge label={label} /><strong>{entries.filter(entry => outcome(entry.report) === label).length}</strong></div>)}
    </div>
    <section className="panel history">
      <div className="history-filters">
        <label className="search"><Search size={17} /><input placeholder="Tìm theo tên clip" aria-label="Tìm theo tên clip"
          value={search} onChange={event => { setSearch(event.target.value); setPage(0); }} /></label>
        <select aria-label="Lọc theo mô hình" value={filterModel} onChange={event => { setFilterModel(event.target.value); setPage(0); }}>
          <option value="">Tất cả mô hình</option><option value="all">So sánh 5 mô hình</option>
          {(Object.keys(models) as Selection[]).map(key => <option key={key} value={key}>{modelTitle(key)}</option>)}
        </select>
        <select aria-label="Lọc theo kết quả" value={filterLabel} onChange={event => { setFilterLabel(event.target.value); setPage(0); }}>
          <option value="">Tất cả kết quả</option>
          {(Object.keys(labels) as Label[]).map(key => <option key={key} value={key}>{labels[key]}</option>)}
        </select>
      </div>
      {!!visible.length ? <div className="table-wrap"><table>
        <thead><tr><th>Clip</th><th>Thời gian</th><th>Mô hình</th><th>Kết quả</th><th>Khung có pose</th><th>Thao tác</th></tr></thead>
        <tbody>{visible.map(entry => {
          const sample = samples.find(item => item.id === entry.sampleId);
          return <tr key={entry.id}>
            <td><span className="history-name">{sample ? <img src={`/samples/${sample.poster}`} alt="" /> : <Film size={20} />}
              <span><strong>{entry.name}</strong><small>{sample ? 'Clip mẫu' : 'Không lưu video upload'}</small></span></span></td>
            <td>{new Date(entry.date).toLocaleString('vi-VN')}</td><td>{modelTitle(entry.report.selection)}</td>
            <td><Badge label={outcome(entry.report)} /></td><td>{format(entry.report.quality.pose_coverage * 100, 1)}%</td>
            <td><div className="row-actions">
              {sample && <button className="icon" title="Phát lại clip mẫu" aria-label={`Phát lại ${entry.name}`} onClick={() => replay(sample, entry.report.selection)}><Play size={17} /></button>}
              <button className="icon" title="Mở chi tiết" aria-label={`Mở chi tiết ${entry.name}`} onClick={() => setDetail(entry)}><FileText size={17} /></button>
              <button className="icon danger-icon" title="Xóa bản ghi" aria-label={`Xóa ${entry.name}`} onClick={() => setConfirm(entry)}><Trash2 size={17} /></button>
            </div></td>
          </tr>;
        })}</tbody>
      </table></div> : <div className="result-empty"><span className="state-icon"><History size={24} strokeWidth={1.6} /></span>
        <strong>{entries.length ? 'Không có bản ghi phù hợp' : 'Chưa có bản ghi'}</strong></div>}
      <footer className="history-footer"><span>{filtered.length ? `${currentPage * perPage + 1}–${Math.min((currentPage + 1) * perPage, filtered.length)} / ${filtered.length}` : '0'} bản ghi</span>
        <div><button className="icon" title="Trang trước" aria-label="Trang trước" disabled={!currentPage} onClick={() => setPage(currentPage - 1)}><ChevronLeft /></button>
          <span>{currentPage + 1} / {pageCount}</span><button className="icon" title="Trang sau" aria-label="Trang sau" disabled={currentPage + 1 >= pageCount}
            onClick={() => setPage(currentPage + 1)}><ChevronRight /></button></div></footer>
    </section>
    {detail && <Modal title="Chi tiết bản ghi" close={() => setDetail(null)} wide>
      <div className="detail-title"><strong>{detail.name}</strong><small>{new Date(detail.date).toLocaleString('vi-VN')}</small></div>
      <Results report={detail.report} selection={detail.report.selection} />
    </Modal>}
    {confirm && <Modal title="Xóa bản ghi?" close={() => setConfirm(null)}>
      <p>Bản ghi <strong>{confirm.name}</strong> sẽ bị xóa khỏi trình duyệt.</p>
      <div className="dialog-actions"><button className="button" onClick={() => setConfirm(null)}>Hủy</button>
        <button className="button danger" onClick={() => { remove(confirm.id); setConfirm(null); }}><Trash2 size={16} /> Xóa bản ghi</button></div>
    </Modal>}
  </>;
}
