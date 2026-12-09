import { scaleLinear } from 'd3-scale';
import { Activity, ChevronDown, Crosshair, FunctionSquare } from 'lucide-react';
import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { format, joints, nearest, poseLabels, type Analysis, type Point, type Selection, type XY } from './data';
import type { Clock } from './player';

type Series = { name: string; color: string; value: (point: Point) => number };
const angle: Series[] = [{ name: 'Góc thân', color: '#087f6f', value: p => p.angle * 180 }];
const hips: Series[] = [
  { name: 'ΔHx', color: '#2464c7', value: p => p.hipDelta[0] },
  { name: 'ΔHy', color: '#b65821', value: p => p.hipDelta[1] },
];
const dashed = (point: Point) => point.kind !== 'direct';
const tick = (n: number) => format(n, Math.abs(n) >= 10 ? 0 : 2);

function Plot({ title, unit, series, points, duration, clock, seek }: {
  title: string; unit: string; series: Series[]; points: Point[];
  duration: number; clock: Clock; seek: (time: number) => void;
}) {
  const wraps = useRef<HTMLDivElement>(null);
  const cursor = useRef<SVGLineElement>(null);
  const values = useRef<HTMLSpanElement>(null);
  const current = useRef<HTMLInputElement>(null);
  const markers = useRef<(SVGCircleElement | null)[]>([]);
  const id = useId();
  const [width, setWidth] = useState(0);
  useEffect(() => {
    if (!wraps.current) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(wraps.current);
    return () => observer.disconnect();
  }, []);
  const geometry = useMemo(() => {
    const left = 51, right = Math.max(left + 1, width - 17), top = 6, bottom = 73;
    const x = scaleLinear([0, duration || 1], [left, right]).clamp(true);
    const all = points.flatMap(p => series.map(s => s.value(p)));
    const low = all.length ? Math.min(0, ...all) : 0, high = all.length ? Math.max(0, ...all) : 1;
    const pad = (high - low) * .13 || .1;
    const y = scaleLinear([low < 0 ? low - pad : 0, high + pad], [bottom, top]).nice(3);
    const segments = series.map(s => {
      const parts = { measured: '', filled: '' };
      points.slice(1).forEach((p, i) => {
        const prior = points[i];
        const kind = dashed(p) || dashed(prior) ? 'filled' : 'measured';
        parts[kind] += `M${x(prior.t)},${y(s.value(prior))}L${x(p.t)},${y(s.value(p))}`;
      });
      return parts;
    });
    return { left, right, top, bottom, x, y, segments };
  }, [points, width, duration, series]);
  const { left, right, top, bottom, x, y, segments } = geometry;
  useEffect(() => clock.subscribe(time => {
    const pos = x(time);
    cursor.current?.setAttribute('x1', String(pos));
    cursor.current?.setAttribute('x2', String(pos));
    if (current.current) current.current.value = String(time);
    const point = nearest(points, time);
    if (values.current) values.current.textContent = point
      ? series.map(s => `${series.length > 1 ? `${s.name} ` : ''}${format(s.value(point), 3)}`).join('  ·  ') : '—';
    series.forEach((s, i) => {
      if (!point) return;
      markers.current[i]?.setAttribute('cx', String(x(point.t)));
      markers.current[i]?.setAttribute('cy', String(y(s.value(point))));
    });
  }), [clock, points, series, x, y, width]);
  const tickCount = width < 440 ? 4 : 6;
  const ticks = Array.from({ length: tickCount }, (_, i) => (duration || 1) * i / (tickCount - 1));
  return <figure className="plot">
    <figcaption><span><strong>{title}</strong><small>{unit}</small></span><span className="plot-value" ref={values}>—</span></figcaption>
    <div className="plot-area" ref={wraps}>
      {width > 70 && <svg width={width} height={94} aria-hidden="true">
        {y.ticks(3).map(n => <g key={n}><line x1={left} x2={right} y1={y(n)} y2={y(n)} className="gridline" />
          <text x={left - 8} y={y(n) + 3.5} textAnchor="end">{tick(n)}</text></g>)}
        {ticks.map((t, i) => <g key={t}><line x1={x(t)} x2={x(t)} y1={top} y2={bottom} className="gridline" />
          <text x={x(t)} y={91} textAnchor={i === ticks.length - 1 ? 'end' : 'middle'}>{format(t, 1)} s</text></g>)}
        {points.map((p, i) => p.kind === 'edge' ? <rect key={p.index} x={x(i ? (points[i - 1].t + p.t) / 2 : 0)} y={top}
          width={Math.max(0, x(i < points.length - 1 ? (points[i + 1].t + p.t) / 2 : duration) - x(i ? (points[i - 1].t + p.t) / 2 : 0))}
          height={bottom - top} fill="#f7e9bf" opacity=".65" /> : null)}
        {series.map((s, i) => <g key={s.name} fill="none" stroke={s.color} strokeWidth="1.8" strokeLinecap="round">
          <path d={segments[i].measured} /><path d={segments[i].filled} strokeDasharray="4 4" />
        </g>)}
        {!!points.length && <><line ref={cursor} x1={left} x2={left} y1={top} y2={bottom} stroke="#283d58" strokeWidth="1" />
          {series.map((s, i) => <circle key={s.name} r={3} fill={s.color} stroke="white" strokeWidth="1" ref={node => { markers.current[i] = node; }} />)}</>}
      </svg>}
      {!!points.length && <input type="range" className="plot-seek" style={{ left, right: width - right }} ref={current}
        aria-labelledby={id} min={0} max={duration} step={0.01} defaultValue={0}
        onChange={event => seek(Number(event.target.value))}
        onPointerDown={event => {
          const box = event.currentTarget.getBoundingClientRect();
          seek(x.invert(left + (event.clientX - box.left) / box.width * (right - left)));
        }} />}
      <span id={id} className="sr-only">Tua video theo biểu đồ {title}</span>
    </div>
  </figure>;
}

export function Charts({ report, joint, onJointChange, selection, clock, seek }: {
  report: Analysis | null; joint: number; onJointChange: (joint: number) => void;
  selection: Selection; clock: Clock; seek: (time: number) => void;
}) {
  const [showJointSpeed, setShowJointSpeed] = useState(true);
  const mode = selection === 'velocity_central' ? 'central' : 'backward';
  const velocity: Series[] = useMemo(() => (selection === 'all' ? ['backward', 'central'] as const : [mode] as const).map(method => ({
    name: method === 'central' ? 'Trung tâm' : 'Lùi', color: method === 'central' ? '#725195' : '#215f9d',
    value: (p: Point) => Math.hypot(...p[method][joint]),
  })), [joint, selection, mode]);
  const trace = report?.trace;
  return <section className="panel charts" aria-label="Tín hiệu chuyển động">
    <header className="panel-heading"><span><Activity size={17} /> <h2>Tín hiệu chuyển động</h2></span>
      <small>{trace ? '32 mốc đầu vào' : 'Chưa có chuỗi đặc trưng'}</small></header>
    {trace && report ? <>
      <div className="trace-legend"><span><i className="solid-line" /> Trực tiếp</span><span><i className="dashed-line" /> Nội suy / điền</span><span><i className="edge-box" /> Thiếu ở biên</span></div>
      <Plot title="Góc thân" unit="độ" points={trace.samples} duration={report.duration} series={angle} clock={clock} seek={seek} />
      <Plot title="Dịch chuyển tâm hông" unit="tọa độ ảnh chuẩn hóa" points={trace.samples} duration={report.duration} series={hips} clock={clock} seek={seek} />
      <div className="joint-controls">
        <label className="switch-label"><input type="checkbox" checked={showJointSpeed} onChange={event => setShowJointSpeed(event.target.checked)} />
          <span className="switch" /> Tốc độ theo bộ phận</label>
        {showJointSpeed && <label className="joint-select"><Crosshair size={16} aria-hidden="true" />
          <select aria-label="Mốc cơ thể" value={joint} onChange={event => onJointChange(Number(event.target.value))}>
            {joints.map((name, i) => <option key={name} value={i}>{i} · {name}</option>)}
          </select>
        </label>}
      </div>
      {showJointSpeed && <Plot title={`Tốc độ tương đối · ${joints[joint]}`} unit="tọa độ tương đối / s" points={trace.samples} duration={report.duration} series={velocity} clock={clock} seek={seek} />}
      <p className="panel-foot">
        {showJointSpeed && (selection === 'stgcn' ? 'Vanilla ST-GCN không nhận kênh vận tốc. ' :
          selection === 'motion_svm' ? 'Motion-SVM tổng hợp tốc độ của các khớp, không dùng riêng mốc đang xem. ' :
            'ME-STGCN-TA nhận hai thành phần vận tốc x/y của 33 mốc, không dùng riêng độ lớn của mốc đang xem. ')}
        Biểu đồ không phải điểm ngã.
      </p>
    </> : <div className="empty-trace"><Activity size={26} strokeWidth={1.4} />
      {report?.status === 'insufficient_pose' ? 'Không đủ pose để tạo chuỗi đặc trưng.' : 'Chưa có kết quả phân tích.'}</div>}
  </section>;
}

const pair = (value: XY) => `(${format(value[0], 4)}; ${format(value[1], 4)})`;
export function Formulas({ report, joint, selection, clock }: {
  report: Analysis | null; joint: number; selection: Selection; clock: Clock;
}) {
  const trace = report?.trace;
  const [point, setPoint] = useState<Point>();
  useEffect(() => clock.subscribe(time => setPoint(trace ? nearest(trace.samples, time) : undefined)), [clock, trace]);
  const torso: XY | undefined = point && [point.shoulder[0] - point.hip[0], point.shoulder[1] - point.hip[1]];
  return <details className="panel formulas">
    <summary><span><FunctionSquare size={18} /> Cách tính</span><ChevronDown size={16} /></summary>
    <div className="formula-body">
      {point && <div className="formula-context"><strong>Mốc {point.index + 1}/32 · {format(point.t, 3)} s</strong>
        <span>{poseLabels[point.kind]} · khung {point.frame + 1}</span><small>Mốc đầu vào gần nhất, không phải mọi khung video.</small>
        <details><summary>Tọa độ vai và hông</summary><div className="landmark-values">
          {[11, 12, 23, 24].map(n => <span key={n}>P{n} · {joints[n]}: <b>{pair(point.landmarks[n])}</b></span>)}
        </div></details></div>}
      {!point && <div className="formula-context"><span>Chưa có giá trị tại mốc đầu vào.</span></div>}
      <dl>
        <dt>Trung điểm vai</dt><dd><code>S = (P₁₁ + P₁₂) / 2</code><b>{point ? pair(point.shoulder) : '—'}</b></dd>
        <dt>Trung điểm hông</dt><dd><code>H = (P₂₃ + P₂₄) / 2</code><b>{point ? pair(point.hip) : '—'}</b></dd>
        <dt>Vector thân</dt><dd><code>R = S − H</code><b>{torso ? pair(torso) : '—'}</b></dd>
        <dt>Góc thân chuẩn hóa</dt><dd><code>θ = atan2(Rₓ, −Rᵧ) / π</code><b>{point ? `${format(point.angle, 4)} · ${format(point.angle * 180, 2)}°` : '—'}</b></dd>
        <dt>Dịch chuyển hông</dt><dd><code>d(t) = H(t) − H(0)</code><b>{point ? pair(point.hipDelta) : '—'}</b></dd>
        <dt>Tọa độ tương đối · P{joint}</dt><dd><code>q = (P − H) / s</code><b>{point ? pair(point.relative[joint]) : '—'}</b></dd>
      </dl>
      <p className="formula-note"><code>s</code> là trung vị độ dài thân hợp lệ trên chuỗi; <code>Δt = T / 31</code> với <code>T</code> là số khung chia FPS danh định.
        {trace && <strong> s = {format(trace.scale, 4)} · Δt = {format(trace.dt, 4)} s</strong>}</p>
      <dl>
        {selection !== 'velocity_central' && <>
          <dt>Vận tốc sai phân lùi{selection === 'stgcn' ? ' (chỉ để đối chiếu)' : ''}</dt>
          <dd><code>(qᵢ − qᵢ₋₁) / Δt</code><b>{point ? pair(point.backward[joint]) : '—'}</b></dd>
        </>}
        {(selection === 'velocity_central' || selection === 'all') && <>
          <dt>Vận tốc sai phân trung tâm</dt><dd><code>(qᵢ₊₁ − qᵢ₋₁) / (2Δt)</code><b>{point ? pair(point.central[joint]) : '—'}</b></dd>
        </>}
      </dl>
      <p className="formula-note">Tọa độ vai, hông và dịch chuyển theo ảnh chuẩn hóa; vận tốc tính theo tọa độ tương đối/s.
        {selection !== 'velocity_central' && ' Sai phân lùi đặt vận tốc ở mốc đầu bằng 0.'}
        {(selection === 'velocity_central' || selection === 'all') && ' Sai phân trung tâm dùng sai phân một phía ở hai đầu.'}</p>
    </div>
  </details>;
}
