import { Maximize, Minus, Pause, Play, Plus, RotateCcw, Volume2, VolumeX } from 'lucide-react';
import { useEffect, useRef, useState, type RefObject } from 'react';
import { mediaTime, nearest, poseLabels, type Analysis, type PoseKind, type Source } from './data';

export type Clock = ReturnType<typeof createClock>;
export function createClock() {
  let time = 0;
  const listeners = new Set<(time: number) => void>();
  return {
    get: () => time,
    set: (value: number) => { time = value; listeners.forEach(listener => listener(value)); },
    subscribe: (listener: (time: number) => void) => {
      listeners.add(listener);
      listener(time);
      return () => { listeners.delete(listener); };
    },
  };
}

export function Player({ source, report, selected, showPose, video, clock, onError, autoplay }: {
  source: Source | null; report: Analysis | null; selected: number; showPose: boolean;
  video: RefObject<HTMLVideoElement | null>; clock: Clock; onError: () => void; autoplay: boolean;
}) {
  const screen = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const position = useRef<HTMLInputElement>(null);
  const timeLabel = useRef<HTMLSpanElement>(null);
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(autoplay);
  const [speed, setSpeed] = useState(1);
  const [duration, setDuration] = useState(0);
  const [kind, setKind] = useState<PoseKind>('missing');
  const [mediaError, setMediaError] = useState(false);
  const [fullscreenError, setFullscreenError] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const media = video.current;
    if (!media) return;
    let token = 0;
    let scheduled = false;
    const useFrames = 'requestVideoFrameCallback' in media;
    const stop = () => {
      if (!scheduled) return;
      if (useFrames) media.cancelVideoFrameCallback(token);
      else cancelAnimationFrame(token);
      scheduled = false;
    };
    const loop = (_time: number, frame?: VideoFrameCallbackMetadata) => {
      scheduled = false;
      clock.set(frame?.mediaTime ?? media.currentTime);
      if (!media.paused && !media.ended) schedule();
    };
    const schedule = () => {
      if (scheduled) return;
      scheduled = true;
      token = useFrames ? media.requestVideoFrameCallback(loop) : requestAnimationFrame(loop);
    };
    const sync = () => { clock.set(media.currentTime); };
    const play = () => { setPlaying(true); sync(); schedule(); };
    const pause = () => { stop(); setPlaying(false); sync(); };
    const events = useFrames ? ['loadeddata', 'seeking', 'seeked'] : ['loadeddata', 'timeupdate', 'seeking', 'seeked'];
    for (const event of events) media.addEventListener(event, sync);
    media.addEventListener('play', play);
    media.addEventListener('pause', pause);
    media.addEventListener('ended', pause);
    sync();
    return () => {
      stop();
      for (const event of events) media.removeEventListener(event, sync);
      media.removeEventListener('play', play);
      media.removeEventListener('pause', pause);
      media.removeEventListener('ended', pause);
    };
  }, [source, video, clock]);

  useEffect(() => {
    const layer = canvas.current;
    const media = video.current;
    if (!layer || !media) return;
    const ctx = layer.getContext('2d');
    if (!ctx) return;
    let previous = '';
    const draw = (time: number, force = false) => {
      if (position.current) position.current.value = String(time);
      if (timeLabel.current) timeLabel.current.textContent = mediaTime(time);
      const frame = report && !media.seeking && nearest(report.frames, time + 0.002, true);
      const width = layer.clientWidth, height = layer.clientHeight;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const key = `${frame ? frame.t : '-'}:${width}:${height}:${media.videoWidth}`;
      if (!force && key === previous) return;
      previous = key;
      const state = frame ? frame.kind : 'missing';
      setKind(old => old === state ? old : state);
      if (layer.width !== Math.round(width * dpr) || layer.height !== Math.round(height * dpr)) {
        layer.width = Math.round(width * dpr);
        layer.height = Math.round(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      if (!showPose || !frame || !frame.points || !media.videoWidth) return;
      const ratio = Math.min(width / media.videoWidth, height / media.videoHeight);
      const w = media.videoWidth * ratio, h = media.videoHeight * ratio;
      const points = frame.points.map(([x, y]) => [(width - w) / 2 + x * w, (height - h) / 2 + y * h]);
      ctx.lineJoin = ctx.lineCap = 'round';
      ctx.beginPath();
      for (const [a, b] of report.edges) { ctx.moveTo(points[a][0], points[a][1]); ctx.lineTo(points[b][0], points[b][1]); }
      ctx.setLineDash(state === 'interpolated' ? [5, 4] : []);
      ctx.lineWidth = 4;
      ctx.strokeStyle = '#111b26a8';
      ctx.stroke();
      ctx.lineWidth = 2;
      ctx.strokeStyle = state === 'direct' ? '#5ce6ae' : '#98caff';
      ctx.stroke();
      ctx.setLineDash([]);
      points.forEach(([x, y], index) => {
        const bony = [11, 12, 23, 24].includes(index);
        ctx.beginPath();
        ctx.arc(x, y, index === selected ? 5.5 : bony ? 3.5 : 2, 0, Math.PI * 2);
        ctx.fillStyle = index === selected ? '#ffcb52' : bony ? '#eafff5' : '#88ffd1';
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = '#132541';
        ctx.stroke();
        if (index === selected || bony) {
          ctx.font = 'bold 10px sans-serif';
          ctx.lineWidth = 3;
          ctx.strokeText(String(index), x + 7, y - 5);
          ctx.fillStyle = '#fff';
          ctx.fillText(String(index), x + 7, y - 5);
        }
      });
    };
    const resize = new ResizeObserver(() => draw(clock.get(), true));
    resize.observe(layer);
    const undo = clock.subscribe(time => draw(time));
    return () => { resize.disconnect(); undo(); };
  }, [source, report, showPose, selected, clock, video]);

  function seek(time: number) {
    const media = video.current;
    if (!media || !Number.isFinite(media.duration)) return;
    media.currentTime = Math.max(0, Math.min(media.duration, time));
    clock.set(media.currentTime);
  }
  async function togglePlay() {
    const media = video.current;
    if (!media) return;
    if (!media.paused) media.pause();
    else {
      if (media.ended) seek(0);
      try { await media.play(); } catch { setMediaError(true); }
    }
  }
  return <div className="video-shell" ref={screen}>
    <div className="screen">
      {source ? <>
        <video ref={video} src={source.url} poster={!ready && source.sample ? `/samples/${source.sample.poster}` : undefined}
          playsInline muted={muted} autoPlay={autoplay} preload="auto"
          onLoadedMetadata={event => { event.currentTarget.playbackRate = speed; setDuration(event.currentTarget.duration || 0); }}
          onLoadedData={() => setReady(true)}
          onError={() => { setMediaError(true); onError(); }} />
        <canvas aria-hidden="true" ref={canvas} />
      </> : <div className="video-empty"><Play size={34} strokeWidth={1.4} /><strong>Chưa chọn video</strong></div>}
      {mediaError && <div className="video-empty error-overlay">Trình duyệt không phát được tệp. Hãy dùng MP4 (H.264).</div>}
      {report && showPose && <span className={`pose-tag ${kind}`}><i />{poseLabels[kind]}</span>}
    </div>
    <div className="video-controls">
      <button type="button" className="icon" title={playing ? 'Tạm dừng' : 'Phát video'} aria-label={playing ? 'Tạm dừng' : 'Phát video'}
        disabled={!source || mediaError} onClick={togglePlay}>{playing ? <Pause /> : <Play />}</button>
      <button className="icon skip-control" title="Lùi 1 giây" aria-label="Lùi 1 giây" disabled={!duration} onClick={() => seek(clock.get() - 1)}><Minus /></button>
      <button className="icon skip-control" title="Tiến 1 giây" aria-label="Tiến 1 giây" disabled={!duration} onClick={() => seek(clock.get() + 1)}><Plus /></button>
      <span className="video-time"><span ref={timeLabel}>00:00</span><span className="video-duration"> / {mediaTime(duration || source?.sample?.duration || 0)}</span></span>
      <input aria-label="Vị trí video" type="range" className="scrubber" ref={position} min={0} max={duration || 1} step={0.01}
        defaultValue={0} disabled={!duration} onChange={event => seek(Number(event.target.value))} />
      <button className="icon audio-control" title={muted ? 'Bật âm' : 'Tắt âm'} aria-label={muted ? 'Bật âm' : 'Tắt âm'} disabled={!source}
        onClick={() => setMuted(!muted)}>{muted ? <VolumeX /> : <Volume2 />}</button>
      <select className="speed" aria-label="Tốc độ phát" value={speed} disabled={!source}
        onChange={event => { const rate = Number(event.target.value); setSpeed(rate); if (video.current) video.current.playbackRate = rate; }}>
        {[0.5, 1, 1.5, 2].map(rate => <option key={rate} value={rate}>{rate}×</option>)}
      </select>
      <button className="icon extra-player-control" title="Về đầu video" aria-label="Về đầu video" disabled={!duration} onClick={() => seek(0)}><RotateCcw /></button>
      <button className="icon" title="Toàn màn hình" aria-label="Toàn màn hình" disabled={!source}
        onClick={() => { const action = document.fullscreenElement ? document.exitFullscreen() : screen.current?.requestFullscreen?.(); action?.catch(() => setFullscreenError(true)); }}><Maximize /></button>
    </div>
    {fullscreenError && <div className="feedback">Trình duyệt không hỗ trợ toàn màn hình.</div>}
  </div>;
}
