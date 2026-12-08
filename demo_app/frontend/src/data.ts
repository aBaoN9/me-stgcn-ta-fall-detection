export const models = {
  motion_svm: { name: 'Motion-SVM', role: 'Đối chứng 1', detail: '49 thống kê · Nhân RBF' },
  stgcn: { name: 'Vanilla ST-GCN', role: 'Đối chứng 2', detail: '3 kênh · Trung bình theo thời gian' },
  no_crop: { name: 'ME-STGCN-TA', role: 'Đề xuất', detail: 'Không cắt đoạn · Sai phân lùi' },
  a3: { name: 'ME-STGCN-TA', role: 'Biến thể 1', detail: 'Cắt đoạn khi huấn luyện · Sai phân lùi' },
  velocity_central: { name: 'ME-STGCN-TA', role: 'Biến thể 2', detail: 'Cắt đoạn khi huấn luyện · Sai phân trung tâm' },
} as const;

export type Model = keyof typeof models;
export type Selection = Model | 'all';
export type Label = 'Fall' | 'ADL' | 'insufficient_pose' | 'mixed';
export type PoseKind = 'direct' | 'interpolated' | 'missing' | 'edge';
export type XY = [number, number];
export type Prediction = { model: Model; label: 'Fall' | 'ADL'; score: number; score_type: 'margin' | 'softmax'; threshold: number };
export type Sample = {
  id: string; file: string; poster: string; label: string; kind: Label; duration: number; source: string;
  condition?: string; external?: boolean; dataset?: string;
};
export type Frame = { t: number; kind: PoseKind; points: XY[] | null };
export type Point = {
  index: number; frame: number; t: number; kind: PoseKind; angle: number; hipDelta: XY;
  shoulder: XY; hip: XY; landmarks: XY[]; relative: XY[]; backward: XY[]; central: XY[];
};
export type Analysis = {
  status: 'ok' | 'insufficient_pose'; selection: Selection; duration: number; elapsed: number;
  quality: { frames: number; pose_coverage: number; sampled_frames_with_direct_pose: number };
  results: Prediction[]; frames: Frame[]; edges: [number, number][];
  trace: { samples: Point[]; scale: number; dt: number } | null;
};
export type Summary = Omit<Analysis, 'frames' | 'trace' | 'edges'>;
export type Entry = { id: string; name: string; sampleId?: string; date: string; report: Summary };
export type Source = { name: string; url: string; file?: File; sample?: Sample };

export const labels: Record<Label, string> = {
  Fall: 'Ngã', ADL: 'Sinh hoạt (ADL)', insufficient_pose: 'Không đủ pose', mixed: 'Khác kết quả',
};
export const poseLabels: Record<PoseKind, string> = {
  direct: 'Pose trực tiếp', interpolated: 'Pose nội suy', missing: 'Thiếu pose', edge: 'Điền ở biên',
};
export const joints = [
  'Mũi','Mắt trái (trong)','Mắt trái','Mắt trái (ngoài)','Mắt phải (trong)','Mắt phải','Mắt phải (ngoài)',
  'Tai trái','Tai phải','Miệng trái','Miệng phải','Vai trái','Vai phải','Khuỷu trái','Khuỷu phải',
  'Cổ tay trái','Cổ tay phải','Ngón út trái','Ngón út phải','Ngón trỏ trái','Ngón trỏ phải',
  'Ngón cái trái','Ngón cái phải','Hông trái','Hông phải','Gối trái','Gối phải',
  'Cổ chân trái','Cổ chân phải','Gót trái','Gót phải','Mũi chân trái','Mũi chân phải',
];
export const format = (n: number, digits = 2) => new Intl.NumberFormat('vi-VN', { maximumFractionDigits: digits }).format(n);
export const mediaTime = (seconds: number) =>
  `${Math.floor(seconds / 60).toString().padStart(2, '0')}:${Math.floor(seconds % 60).toString().padStart(2, '0')}`;
export const sampleSource = (sample: Sample): Source => ({ name: sample.label, url: `/samples/${sample.file}`, sample });
export const modelTitle = (selection: Selection) => selection === 'all' ? 'So sánh 5 mô hình'
  : `${models[selection].name}${['no_crop', 'a3', 'velocity_central'].includes(selection) ? ` (${selection})` : ''}`;

export function outcome(data: Summary): Label {
  return data.status === 'insufficient_pose' ? data.status
    : data.results.every(item => item.label === data.results[0]?.label) ? data.results[0]?.label ?? 'mixed' : 'mixed';
}

export function nearest<T extends { t: number }>(items: T[], time: number, floor = false): T | undefined {
  if (!items.length) return undefined;
  let left = 0, right = items.length - 1;
  while (left < right) {
    const middle = (left + right + 1) >> 1;
    if (items[middle].t <= time) left = middle;
    else right = middle - 1;
  }
  return !floor && left + 1 < items.length && Math.abs(items[left + 1].t - time) < Math.abs(items[left].t - time)
    ? items[left + 1] : items[left];
}

const historyKey = 'pose-analysis-history-v1';
export function loadHistory(): Entry[] {
  try {
    const entries: unknown = JSON.parse(localStorage.getItem(historyKey) ?? '[]');
    return Array.isArray(entries) ? entries.filter(e => e?.id && e?.report?.quality && Array.isArray(e?.report?.results)) : [];
  } catch {
    return [];
  }
}
export function saveHistory(entries: Entry[]) {
  try {
    localStorage.setItem(historyKey, JSON.stringify(entries));
    return true;
  } catch {
    return false;
  }
}
