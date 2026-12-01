import type { DeviationDirection, FrameMapKind, Segment, SegmentVerdict, TimingLabel } from '@/types/analysis';

/** 화면에서 쓰는 색 톤. components/Badge 의 tone 과 같은 이름을 쓴다. */
export type Tone = 'neutral' | 'good' | 'bad' | 'warn' | 'speed' | 'extra' | 'substitute';

/**
 * 화면에서 구간 하나를 평가하는 말 (타임라인 색 · 범례 · 칩). 응답의 세 축을 합친다:
 *   verdict     구조: 그 자리에서 둘 다 그 동작을 했는지. match 는 "같은 동작을 했다" 일 뿐 잘했다는 뜻이 아니다
 *   timing      빠르기 (match 에만)
 *   deviations  자세 (match 에만)
 * correct(초록)는 같은 동작을 알맞은 빠르기로, 코치와 같은 자세로 한 구간뿐이다. 자세와 빠르기가 둘 다 다르면
 * 색은 빠르기를 따르고 (2026-12-01 결정), 칩 글귀(segmentIssueLabels)에는 둘 다 적는다.
 */
export type SegmentStatus = 'correct' | 'pose' | 'slow' | 'fast' | Exclude<SegmentVerdict, 'match'>;

/**
 * 자세가 코치와 같다고 볼 각도 차이 (도). 임시 기준 (팀과 정할 것): 백엔드가 같은 자세로 보는 한계
 * (backend constants POSE_SAME_DEG = 8°) 와 같아서, 응답에 편차가 하나라도 있으면 correct 가 아니다.
 * 이 값을 올리면 가이던스(takeaways · 부채꼴)도 같은 기준으로 걸러야 초록 구간에 고칠 말이 붙지 않는다.
 */
export const POSE_TOLERANCE_DEG = 8;

/** 코치와 자세가 다른 뼈가 있는지 */
export function hasPoseGap(segment: Segment): boolean {
  return segment.deviations.some((d) => d.angleDiffDeg >= POSE_TOLERANCE_DEG);
}

export function segmentStatus(segment: Segment): SegmentStatus {
  if (segment.verdict !== 'match') return segment.verdict;
  if (segment.timing && segment.timing.label !== 'ok') return segment.timing.label;
  if (hasPoseGap(segment)) return 'pose';
  return 'correct';
}

/** 구간에서 코치와 다른 점 전부 (칩 글귀). 같은 동작이면 자세 · 빠르기 순서로 다른 것만, 코치와 같으면 빈 배열 */
export function segmentIssueLabels(segment: Segment): string[] {
  if (segment.verdict !== 'match') return [STATUS_LABEL[segment.verdict]];
  const labels: string[] = [];
  if (hasPoseGap(segment)) labels.push(STATUS_LABEL.pose);
  if (segment.timing && segment.timing.label !== 'ok') labels.push(STATUS_LABEL[segment.timing.label]);
  return labels;
}

export const STATUS_LABEL: Record<SegmentStatus, string> = {
  correct: '코치와 같음',
  pose: '자세 차이',
  slow: '느림',
  fast: '빠름',
  missing: '빠진 동작',
  extra: '코치에게 없는 동작',
  substitute: '코치와 다른 동작',
};

/**
 * 상태 종류마다 한 색: 코치와 같음 초록 · 자세 차이 주황 · 빠르기 청록 · 빠진 동작 빨강 · 코치에게 없는 동작 보라 · 코치와 다른 동작 분홍.
 * 느림과 빠름은 같은 색이고 글자(칩 · 범례 · 상세 뱃지)로 나눈다.
 */
export const STATUS_TONE: Record<SegmentStatus, Tone> = {
  correct: 'good',
  pose: 'warn',
  slow: 'speed',
  fast: 'speed',
  missing: 'bad',
  extra: 'extra',
  substitute: 'substitute',
};

export const TIMING_LABEL: Record<TimingLabel, string> = {
  ok: '알맞음',
  slow: '느림',
  fast: '빠름',
};

export const TIMING_TONE: Record<TimingLabel, Tone> = {
  ok: 'good',
  slow: 'speed',
  fast: 'speed',
};

/** "코치보다 ○○ 12.3°" 의 ○○ */
export const DIRECTION_LABEL: Record<DeviationDirection, string> = {
  up: '위로',
  down: '아래로',
  forward: '앞으로',
  backward: '뒤로',
  inward: '안쪽으로',
  outward: '바깥쪽으로',
  left: '왼쪽으로',
  right: '오른쪽으로',
};

/** 한쪽만 움직이는 재생 프레임에 붙이는 말. 둘 다 움직이면(together) 아무것도 보여주지 않는다 */
export const WAITING_LABEL: Record<Exclude<FrameMapKind, 'together'>, string> = {
  coachAhead: '코치만 움직이는 중',
  coachWaits: '나만 움직이는 중',
};

/** 재생 시각(초)에 해당하는 구간 */
export function segmentAtTime(segments: Segment[], sec: number): Segment | null {
  for (const s of segments) {
    if (!s.studentRange) continue;
    const [a, b] = s.studentRange;
    if (sec >= a && sec < b) return s;
  }
  // 끝 프레임은 마지막 구간으로
  const last = [...segments].reverse().find((s) => s.studentRange);
  if (last?.studentRange && sec >= last.studentRange[1]) return last;
  return null;
}
