import type { BoneDeviation, DeviationDirection, Segment, SkeletonSequence, Vec3 } from '@/types/analysis';
import type { ExerciseType } from '@/types/exercise';
import { BONES, boneLabel } from './skeleton';
import { DIRECTION_LABEL } from './segments';

/**
 * 동작 가이던스 (PLAN.md 9): 응답의 구간 판정 · 타이밍 · 뼈 편차를 "다음엔 이렇게" 로 바꾸는 순수 함수.
 * 3D 뷰어(화살표 · 색)와 결과 화면 목록이 같은 문구를 쓴다.
 */

/** 이 각도(도) 이상이면 빨강(bad), 아래면 주황(warn). 백엔드는 이미 "같다" 기준 이상인 뼈만 보낸다 */
export const SEVERE_DEG = 20;

export type Severity = 'warn' | 'bad';

export function severity(deg: number): Severity {
  return deg >= SEVERE_DEG ? 'bad' : 'warn';
}

/** three.js 재질용 (CSS 토큰과 같은 값) */
export const SEVERITY_HEX: Record<Severity, string> = { warn: '#d9830f', bad: '#d64545' };
export const TARGET_HEX = '#1e9e63';

/** 내 뼈가 코치보다 direction 쪽이면, 고칠 방향은 그 반대 */
const FIX_DIRECTION: Record<DeviationDirection, DeviationDirection> = {
  up: 'down',
  down: 'up',
  forward: 'backward',
  backward: 'forward',
  inward: 'outward',
  outward: 'inward',
  left: 'right',
  right: 'left',
};

/** 받침이 있으면 a(을 · 은), 없으면 b(를 · 는) */
function josa(word: string, a: string, b: string): string {
  const c = word.charCodeAt(word.length - 1);
  const hasFinal = c >= 0xac00 && c <= 0xd7a3 && (c - 0xac00) % 28 !== 0;
  return word + (hasFinal ? a : b);
}

export interface Cue {
  /** 몸으로 옮길 수 있는 한 줄. 예: "더 깊이 앉으세요" */
  title: string;
  /** 근거. 예: "왼쪽 허벅지 · 코치보다 아래로 21°" */
  detail: string;
  severity: Severity;
  deg: number;
}

type BonePart = 'thigh' | 'shin' | 'torso' | 'head' | 'upper_arm' | 'forearm' | 'clavicle' | 'pelvis';

/**
 * 종목별로 몸의 말로 바꾼 문구. [뼈 종류][내 뼈가 향한 쪽]. 없으면 "뼈 → 고칠 방향 각도" 로 쓴다.
 * 스쿼트: 허벅지가 코치보다 아래로 = 덜 앉았다, 정강이가 앞으로 = 무릎이 앞으로 나갔다.
 */
const EXERCISE_CUES: Partial<
  Record<ExerciseType, Partial<Record<BonePart, Partial<Record<DeviationDirection, string>>>>>
> = {
  squat: {
    thigh: {
      down: '더 깊이 앉으세요',
      up: '조금 덜 앉아도 돼요',
      inward: '무릎을 바깥으로 벌리세요',
      outward: '무릎을 조금 모으세요',
    },
    shin: {
      forward: '무릎이 앞으로 덜 나가게 하세요',
      backward: '무릎을 조금 더 앞으로 보내세요',
      inward: '무릎이 안으로 모이지 않게 하세요',
    },
    torso: {
      forward: '가슴을 더 세우세요',
      backward: '상체를 조금 더 숙이세요',
      left: '몸통을 가운데로 세우세요',
      right: '몸통을 가운데로 세우세요',
    },
    head: { down: '시선을 앞으로 두세요', up: '턱을 살짝 당기세요' },
  },
};

function bonePart(bone: string): BonePart {
  return bone.replace(/^(left|right)_/, '') as BonePart;
}

export function deviationCue(exercise: ExerciseType, d: BoneDeviation): Cue {
  const deg = Math.round(d.angleDiffDeg);
  const label = boneLabel(d.bone);
  const base = { severity: severity(d.angleDiffDeg), deg: d.angleDiffDeg };
  if (!d.direction)
    return { ...base, title: `${label} 각도를 코치에 맞추세요`, detail: `${label} · 코치와 ${deg}° 차이` };
  const fix = FIX_DIRECTION[d.direction];
  const title =
    EXERCISE_CUES[exercise]?.[bonePart(d.bone)]?.[d.direction] ?? `${label}: ${DIRECTION_LABEL[fix]} ${deg}°`;
  return { ...base, title, detail: `${label} · 코치보다 ${DIRECTION_LABEL[d.direction]} ${deg}°` };
}

/** 3D 라벨용 짧은 말: "위로 21°" (고칠 방향) */
export function fixLabel(d: BoneDeviation): string {
  const deg = Math.round(d.angleDiffDeg);
  return d.direction ? `${DIRECTION_LABEL[FIX_DIRECTION[d.direction]]} ${deg}°` : `${deg}°`;
}

/** 구간의 타이밍 · 판정을 고칠 말로. 고칠 게 없으면 null */
export function segmentCue(segment: Segment): Omit<Cue, 'deg'> | null {
  const { timing, verdict, label } = segment;
  if (verdict === 'missing')
    return { title: `'${label}' 동작을 넣어 보세요`, detail: '코치는 하는데 내 영상에는 없어요', severity: 'bad' };
  if (verdict === 'extra')
    return {
      title: `'${label}'${josa(label, '은', '는').slice(label.length)} 코치에게 없는 동작이에요`,
      detail: '이 구간은 빼고 이어서 움직여 보세요',
      severity: 'warn',
    };
  if (!timing || timing.label === 'ok') return null;
  const x = `×${timing.ratio.toFixed(2)}`;
  return timing.label === 'fast'
    ? {
        title: `${josa(label, '을', '를')} 더 천천히`,
        detail: `코치보다 빨라요 (${x})`,
        severity: timing.ratio < 0.67 ? 'bad' : 'warn',
      }
    : {
        title: `${josa(label, '을', '를')} 조금 더 빠르게`,
        detail: `코치보다 느려요 (${x})`,
        severity: timing.ratio > 1.5 ? 'bad' : 'warn',
      };
}

/* ---------------------------------------------------------------- */
/* 화살표: 무엇을 어디로 옮기나                                          */
/* ---------------------------------------------------------------- */

/** 두 발목의 가운데 */
function ankleMid(frame: Vec3[], names: string[]): Vec3 | null {
  const l = frame[names.indexOf('left_ankle')];
  const r = frame[names.indexOf('right_ankle')];
  if (!l || !r) return null;
  return [(l[0] + r[0]) / 2, (l[1] + r[1]) / 2, (l[2] + r[2]) / 2];
}

/**
 * 코치를 내 발 위에 세우는 이동 (두 발목의 가운데를 맞춘다. 오버레이 영상의 발 기준과 같은 생각).
 * 이렇게 세워야 골반 · 무릎 위치 차이가 그대로 "어디로 옮기면 되는지" 가 된다.
 */
export function feetOffset(student: Vec3[], studentNames: string[], coach: Vec3[], coachNames: string[]): Vec3 {
  const s = ankleMid(student, studentNames);
  const c = ankleMid(coach, coachNames);
  return s && c ? [s[0] - c[0], s[1] - c[1], s[2] - c[2]] : [0, 0, 0];
}

export function moveBy(frame: Vec3[], offset: Vec3): Vec3[] {
  return frame.map((p) => [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]);
}

/**
 * 화살표 하나.
 *  move    다리: 발이 바닥에 붙어 있으니 관절을 옮긴다. 내 관절 → 내 발 위에 세운 코치의 같은 관절.
 *          허벅지가 위 · 아래로 다르면 앉은 깊이라서 골반을 높이로만(depth: 앞뒤 차이는 빼서, 선 자세에서
 *          엉뚱한 화살표가 생기지 않게), 그 밖의 허벅지 · 정강이 차이는 그쪽 무릎을.
 *  rotate  상체 · 팔: 뼈 시작 관절을 중심으로 코치 뼈 방향까지 돌린다 (몸통 기울기처럼 위치보다 각도가 중요한 것).
 */
export type GuideArrow =
  | { kind: 'move'; joint: string; deviation: BoneDeviation; depth?: boolean }
  | { kind: 'rotate'; deviation: BoneDeviation };

export function arrowFor(d: BoneDeviation): GuideArrow {
  const part = bonePart(d.bone);
  const side = /^(left|right)_/.exec(d.bone)?.[1];
  if (part === 'thigh' && (d.direction === 'up' || d.direction === 'down'))
    return { kind: 'move', joint: 'pelvis', deviation: d, depth: true };
  if ((part === 'thigh' || part === 'shin') && side) return { kind: 'move', joint: `${side}_knee`, deviation: d };
  return { kind: 'rotate', deviation: d };
}

/** 그릴 화살표 (큰 편차부터 max 개). 같은 관절을 옮기는 것은 하나만 (양쪽 허벅지 → 골반 화살표 하나) */
export function guideArrows(deviations: BoneDeviation[], max = 2): GuideArrow[] {
  const out: GuideArrow[] = [];
  const seen = new Set<string>();
  for (const d of deviations) {
    const arrow = arrowFor(d);
    const key = arrow.kind === 'move' ? arrow.joint : d.bone;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(arrow);
    if (out.length >= max) break;
  }
  return out;
}

/** 이만큼(m) 넘게 코치 골반이 내려가는 구간을 하강으로 본다 */
const DESCENT_DROP_M = 0.05;

/** 구간 동안 코치 골반이 내려가는지 (하강). 동작의 국면은 코치가 정한다 (재생 순서의 코치 프레임) */
export function isDescent(segment: Segment, coach: SkeletonSequence, fps: number): boolean {
  const pelvis = coach.jointNames.indexOf('pelvis');
  const n = coach.frames.length;
  if (!segment.studentRange || pelvis < 0 || n === 0) return false;
  const a = Math.min(n - 1, Math.max(0, Math.round(segment.studentRange[0] * fps)));
  const b = Math.min(n - 1, Math.max(0, Math.round(segment.studentRange[1] * fps) - 1));
  return b > a && coach.frames[b][pelvis][1] - coach.frames[a][pelvis][1] < -DESCENT_DROP_M;
}

/** 앉은 깊이에 대한 편차인지 (허벅지가 위 · 아래로 다름 → 골반 높이 화살표) */
export function isDepthDeviation(d: BoneDeviation): boolean {
  const arrow = arrowFor(d);
  return arrow.kind === 'move' && arrow.depth === true;
}

/**
 * 이 구간에서 가이던스(문구 · 화살표 · 색)로 보여줄 편차.
 * 앉은 깊이는 하강 구간에만 단다. 상승 구간의 같은 차이(허벅지가 코치보다 아래로)는 덜 앉은 채 올라온 결과라,
 * 거기서도 "더 깊이 앉으세요" 를 말하면 같은 말을 두 번 하게 된다.
 */
export function guidedDeviations(segment: Segment, coach: SkeletonSequence, fps: number): BoneDeviation[] {
  if (!segment.deviations.some(isDepthDeviation) || isDescent(segment, coach, fps)) return segment.deviations;
  return segment.deviations.filter((d) => !isDepthDeviation(d));
}

/** 재생 프레임 k 에서, 코치를 내 발 위에 세웠을 때 내 골반이 코치보다 몇 cm 높은지 (낮으면 음수) */
export function pelvisGapCm(student: SkeletonSequence, coach: SkeletonSequence, k: number): number | null {
  const s = student.frames[k];
  const c = coach.frames[k];
  if (!s || !c) return null;
  const sp = s[student.jointNames.indexOf('pelvis')];
  const cp = c[coach.jointNames.indexOf('pelvis')];
  if (!sp || !cp) return null;
  const offset = feetOffset(s, student.jointNames, c, coach.jointNames);
  return (sp[1] - (cp[1] + offset[1])) * 100;
}

export interface TakeawayItem {
  key: string;
  title: string;
  detail: string;
  severity: Severity;
  /** 눌렀을 때 보여줄 구간과 뼈 (뼈가 있으면 그 뼈 차이가 가장 큰 순간으로) */
  segmentId: string;
  bone?: string;
}

/**
 * "다음 운동 때 기억할 것": 모든 구간에서 같은 말이 되는 것끼리 묶어(왼쪽 · 오른쪽 허벅지 → "더 깊이 앉으세요")
 * 가장 큰 것부터 max 개. 자세(각도 큰 순) → 타이밍 → 빠진 / 추가 동작 순.
 */
export function takeaways(
  segments: Segment[],
  exercise: ExerciseType,
  max = 3,
  /** 있으면 앉은 깊이를 각도 대신 엉덩이 높이 차이(cm)로 말한다 */
  bodies?: { student: SkeletonSequence; coach: SkeletonSequence; fps: number },
): TakeawayItem[] {
  const pose = new Map<string, { cue: Cue; segment: Segment; deviation: BoneDeviation; where: Set<string> }>();
  for (const s of segments) {
    for (const d of bodies ? guidedDeviations(s, bodies.coach, bodies.fps) : s.deviations) {
      const cue = deviationCue(exercise, d);
      const cur = pose.get(cue.title);
      if (!cur || cur.cue.deg < cue.deg)
        pose.set(cue.title, { cue, segment: s, deviation: d, where: cur?.where ?? new Set() });
      pose.get(cue.title)!.where.add(s.label);
    }
  }
  const items: TakeawayItem[] = [...pose.values()]
    .sort((a, b) => b.cue.deg - a.cue.deg)
    .map(({ cue, segment, deviation, where }) => {
      let worst = cue.detail;
      const arrow = arrowFor(deviation);
      if (bodies && arrow.kind === 'move' && arrow.joint === 'pelvis') {
        const k = guidanceFrame(segment, deviation, bodies.student, bodies.coach, bodies.fps);
        const gap = k === null ? null : pelvisGapCm(bodies.student, bodies.coach, k);
        if (gap !== null && Math.abs(gap) >= 2)
          worst = `엉덩이가 코치보다 ${Math.round(Math.abs(gap))}cm ${gap > 0 ? '높아요' : '낮아요'}`;
      }
      return {
        key: `pose:${cue.title}`,
        title: cue.title,
        detail: `${[...where].join(' · ')} 구간 · 가장 클 때 ${worst}`,
        severity: cue.severity,
        segmentId: segment.id,
        bone: deviation.bone,
      };
    });
  const rank = (s: Segment) => (s.verdict === 'match' ? 0 : 1);
  const seen = new Set<string>();
  for (const s of [...segments].sort((a, b) => rank(a) - rank(b))) {
    const cue = segmentCue(s);
    if (!cue || seen.has(cue.title)) continue;
    seen.add(cue.title);
    items.push({ key: `seg:${s.id}`, ...cue, segmentId: s.id });
  }
  return items.slice(0, max);
}

/** 뼈 이름 → [시작 관절, 끝 관절] 인덱스 (jointNames 기준). 없으면 null */
export function boneJoints(jointNames: string[], bone: string): [number, number] | null {
  const def = BONES.find((b) => b.name === bone);
  if (!def) return null;
  const a = jointNames.indexOf(def.from);
  const b = jointNames.indexOf(def.to);
  return a < 0 || b < 0 ? null : [a, b];
}

function direction(frame: Vec3[], [a, b]: [number, number]): Vec3 {
  const v: Vec3 = [frame[b][0] - frame[a][0], frame[b][1] - frame[a][1], frame[b][2] - frame[a][2]];
  const n = Math.hypot(...v) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
}

/** 두 뼈 방향 사이 각도 (도). 관절 인덱스는 각자의 jointNames 기준 (코치는 좌우 반전으로 순서가 다를 수 있다) */
export function boneAngle(
  student: Vec3[],
  coach: Vec3[],
  studentJoints: [number, number],
  coachJoints: [number, number],
): number {
  const u = direction(student, studentJoints);
  const w = direction(coach, coachJoints);
  return (Math.acos(Math.min(1, Math.max(-1, u[0] * w[0] + u[1] * w[1] + u[2] * w[2]))) * 180) / Math.PI;
}

/**
 * 구간 안에서 그 뼈가 코치와 가장 다른 재생 프레임 (구간을 누르면 이 순간을 보여준다).
 * student · coach 는 같은 재생 순서로 온다 (frameMap.coachFrame[k] = k).
 */
export function peakFrame(
  segment: Segment,
  bone: string,
  student: SkeletonSequence,
  coach: SkeletonSequence,
  fps: number,
): number | null {
  if (!segment.studentRange) return null;
  const joints = boneJoints(student.jointNames, bone);
  const coachJoints = boneJoints(coach.jointNames, bone);
  if (!joints || !coachJoints) return null;
  const n = student.frames.length;
  const from = Math.max(0, Math.round(segment.studentRange[0] * fps));
  const to = Math.min(n - 1, Math.round(segment.studentRange[1] * fps) - 1);
  let best: number | null = null;
  let bestDeg = -1;
  for (let k = from; k <= to; k++) {
    if (!coach.frames[k]) continue;
    const deg = boneAngle(student.frames[k], coach.frames[k], joints, coachJoints);
    if (deg > bestDeg) [best, bestDeg] = [k, deg];
  }
  return best;
}

/** 구간 안에서 코치 골반이 가장 낮은 재생 프레임 (바닥 순간) */
export function bottomFrame(segment: Segment, coach: SkeletonSequence, fps: number): number | null {
  const pelvis = coach.jointNames.indexOf('pelvis');
  const n = coach.frames.length;
  if (!segment.studentRange || pelvis < 0 || n === 0) return null;
  const from = Math.max(0, Math.round(segment.studentRange[0] * fps));
  const to = Math.min(n - 1, Math.round(segment.studentRange[1] * fps) - 1);
  let best: number | null = null;
  for (let k = from; k <= to; k++) {
    if (best === null || coach.frames[k][pelvis][1] < coach.frames[best][pelvis][1]) best = k;
  }
  return best;
}

/**
 * 편차를 보여줄 순간 (구간 · 카드를 누르면 여기로 간다).
 * 앉은 깊이는 바닥 순간(코치 골반이 가장 낮을 때): 하강 중간에는 코치가 더 빨리 내려가서 생긴 차이까지 섞여
 * 깊이가 부풀려진다 (테스트 쌍: 하강 중간 24cm, 바닥 15cm). 그 밖의 편차는 그 뼈가 코치와 가장 다른 순간.
 */
export function guidanceFrame(
  segment: Segment,
  deviation: BoneDeviation,
  student: SkeletonSequence,
  coach: SkeletonSequence,
  fps: number,
): number | null {
  if (isDepthDeviation(deviation)) return bottomFrame(segment, coach, fps);
  return peakFrame(segment, deviation.bone, student, coach, fps);
}
