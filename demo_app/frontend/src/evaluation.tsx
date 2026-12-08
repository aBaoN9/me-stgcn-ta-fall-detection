import { BarChart3, Database, Play } from 'lucide-react';
import { useEffect, useState } from 'react';
import { format, labels, modelTitle, type Analysis, type Model, type Prediction, type Sample } from './data';

type Clip = {
  id: string; label: string; group: string; kind: 'Fall' | 'ADL'; quality: Analysis['quality'];
  status: Analysis['status']; results: Partial<Record<Model, Prediction>>;
};
type Evaluation = { models: Model[]; clips: Clip[] };
const groups = [
  { id: 'cauca', name: 'CAUCAFall', note: 'Góc cao, thiếu sáng và che khuất.' },
  { id: 'urfd-horizontal', name: 'URFD · góc ngang', note: 'Ngã và sinh hoạt, góc camera song song mặt sàn.' },
  { id: 'urfd-ceiling', name: 'URFD · góc trần', note: 'Cùng 4 sự kiện ngã với nhóm góc ngang. Không có ADL quay trần trong phép thử.' },
  { id: 'state', name: 'State-to-Fall + ADL', note: 'Video trong nhà, ngã từ đứng, ngồi hoặc nằm.' },
];

export function ExternalEvaluation({ samples, openClip }: { samples: Sample[]; openClip: (sample: Sample) => void }) {
  const [group, setGroup] = useState(groups[0]);
  const [report, setReport] = useState<Evaluation>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/external-evaluation', { signal: controller.signal }).then(response => {
      if (!response.ok) throw new Error('Evaluation unavailable');
      return response.json() as Promise<Evaluation>;
    }).then(setReport).catch(error => { if (error.name !== 'AbortError') setFailed(true); });
    return () => controller.abort();
  }, []);
  const clips = report?.clips.filter(clip => clip.group === group.id) ?? [];
  const falls = clips.filter(clip => clip.kind === 'Fall');
  const adl = clips.filter(clip => clip.kind === 'ADL');
  const correct = (subset: Clip[], model: Model) => subset.filter(clip => clip.results[model]?.label === clip.kind).length;
  const ratio = (subset: Clip[], model: Model) => subset.length ? `${correct(subset, model)}/${subset.length}` : '—';
  return <>
    <div className="page-heading"><div><p className="eyebrow"><BarChart3 size={14} /> 5 cấu hình · 3 nguồn ngoài</p><h1>Đánh giá ngoài</h1></div></div>
    {failed ? <div className="feedback" role="alert">Không tải được kết quả đánh giá ngoài.</div> :
      !report ? <div className="panel result-empty" role="status">Đang tải kết quả…</div> : <>
      <div className="eval-toolbar">
        <label><Database size={16} /><span>Bộ mẫu</span>
          <select aria-label="Bộ mẫu ngoài" value={group.id} onChange={event => setGroup(groups.find(item => item.id === event.target.value) ?? groups[0])}>
            {groups.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>
        <span>{clips.length} clip · {falls.length} Ngã · {adl.length} ADL</span>
      </div>
      <section className="panel evaluation" aria-label="Tổng hợp theo mô hình">
        <header className="panel-heading"><span><BarChart3 size={17} /><h2>{group.name}</h2></span></header>
        <div className="table-wrap" tabIndex={0} aria-label="Bảng tổng hợp">
          <table className="eval-summary"><thead><tr><th scope="col">Mô hình</th><th scope="col">Đúng / tổng</th><th scope="col">Ngã đúng</th>
            <th scope="col">ADL đúng</th><th scope="col">Bỏ sót ngã</th><th scope="col">Báo nhầm ngã</th><th scope="col">Thiếu pose</th></tr></thead>
            <tbody>{report.models.map(model => <tr key={model}>
              <th scope="row">{modelTitle(model)}</th>
              <td><div className="eval-ratio"><span aria-hidden="true"><i style={{ width: `${100 * correct(clips, model) / (clips.length || 1)}%` }} /></span><strong>{ratio(clips, model)}</strong></div></td>
              <td>{ratio(falls, model)}</td><td>{ratio(adl, model)}</td>
              <td>{falls.length ? falls.filter(clip => clip.results[model]?.label === 'ADL').length : '—'}</td>
              <td>{adl.length ? adl.filter(clip => clip.results[model]?.label === 'Fall').length : '—'}</td>
              <td>{clips.filter(clip => clip.status === 'insufficient_pose').length}</td>
            </tr>)}</tbody>
          </table>
        </div>
        <p className="panel-foot">{group.note} Thiếu pose vẫn nằm trong mẫu số, nhưng không được tính là dự đoán Ngã hay ADL. Các clip chọn lọc không đại diện cho toàn bộ dataset.</p>
      </section>
      <section className="panel evaluation" aria-label="Chi tiết theo clip">
        <header className="panel-heading"><span><Database size={16} /><h2>Chi tiết theo clip</h2></span></header>
        <div className="table-wrap" tabIndex={0} aria-label="Bảng dự đoán từng clip">
          <table className="eval-clips"><thead><tr><th scope="col">Clip</th><th scope="col">Nhãn gốc</th><th scope="col">Khung có pose</th>
            {report.models.map(model => <th key={model} scope="col">{modelTitle(model)}</th>)}</tr></thead>
            <tbody>{clips.map(clip => {
              const sample = samples.find(item => item.id === clip.id);
              return <tr key={clip.id}><th scope="row">{sample
                ? <button className="eval-play" onClick={() => openClip(sample)}><Play size={14} />{clip.label}</button> : clip.label}</th>
                <td>{clip.kind === 'Fall' ? 'Ngã' : 'ADL'}</td><td>{format(clip.quality.pose_coverage * 100, 1)}%</td>
                {report.models.map(model => {
                  const predicted = clip.results[model]?.label;
                  return <td key={model}><span className={`eval-pred ${!predicted ? 'absent' : predicted === clip.kind ? 'correct' : 'wrong'}`}>
                    {!predicted ? labels.insufficient_pose : predicted === 'Fall' ? 'Ngã' : 'ADL'}
                    {predicted && predicted !== clip.kind && <small> · Sai</small>}
                  </span></td>;
                })}
              </tr>;
            })}</tbody>
          </table>
        </div>
      </section>
    </>}
  </>;
}
