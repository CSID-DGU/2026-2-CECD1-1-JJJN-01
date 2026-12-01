import type { BoneDeviation, DeviationDirection, Segment, SkeletonSequence, Vec3 } from '@/types/analysis';
import type { ExerciseType } from '@/types/exercise';
import { BONES, boneLabel } from './skeleton';
import { DIRECTION_LABEL } from './segments';

/**
 * 동작 가이던스 (PLAN.md 9): 응답의 구간 판정 · 타이밍 · 뼈 편차를 "다음엔 이렇게" 로 바꾸는 순수 함수.
 * 3D 뷰어(부채꼴 문구)와 결과 화면 목록이 같은 문구를 쓴다.
 */

/** 이 각도(도) 이상이면 빨강(bad), 아래면 주황(warn). 백엔드는 이미 "같다" 기준 이상인 뼈만 보낸다 */
export const SEVERE_DEG = 20;

export type Severity = 'warn' | 'bad';

export function severity(deg: number): Severity {
  return deg >= SEVERE_DEG ? 'bad' : 'warn';
}

/** 부채꼴 색. three.js 재질용 (CSS 토큰 good 과 같은 값) */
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
  /** 근거. 예: "왼쪽 허벅지 · 코치보다 아래로 21°". 각도는 구간에서 가장 크게 달랐던 순간의 값이라 보여줄 때 그렇게 밝힌다 (takeaways) */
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
    // 문구표에 없으면 "왼쪽 위팔: 위로". 제목은 3D 라벨에도 쓰여서 숫자를 넣지 않는다 (숫자는 구간 최대값이라 detail 에만)
    EXERCISE_CUES[exercise]?.[bonePart(d.bone)]?.[d.direction] ?? `${label}: ${DIRECTION_LABEL[fix]}`;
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
export function ankleMid(frame: Vec3[], names: string[]): Vec3 | null {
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
  /** 눌렀을 때 보여줄 구간과 뼈 (뼈가 있으면 그 뼈를 보여줄 순간으로: guidanceFrame) */
  segmentId: string;
  bone?: string;
}

/**
 * "다음 운동 때 기억할 것": 모든 구간에서 같은 말이 되는 것끼리 묶어(왼쪽 · 오른쪽 허벅지 → "더 깊이 앉으세요")
 * 가장 큰 것부터 max 개. 자세(각도 큰 순) → 타이밍 → 빠진 동작 / 코치에게 없는 동작 순.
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
        const k = guidanceFrame(segment, deviation.bone, bodies.student, bodies.coach, bodies.fps);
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

/**
 * 각도 부채꼴의 [중심 관절, 도는 관절] 인덱스. 다리(허벅지 · 정강이)는 발이 바닥에 붙어 있으니 아래 관절(무릎 · 발목)이
 * 중심이고 위 관절(골반 · 무릎)이 돈다: 스쿼트 깊이라면 무릎을 중심으로 골반이 코치 골반 쪽으로.
 * 그 밖(몸통 · 팔 · 머리)은 뼈의 시작 관절이 중심. 두 뼈 사이 각도는 어느 끝을 중심으로 잡아도 같다
 */
export function wedgeJoints(jointNames: string[], bone: string): [number, number] | null {
  const joints = boneJoints(jointNames, bone);
  if (!joints) return null;
  return /_(thigh|shin)$/.test(bone) ? [joints[1], joints[0]] : joints;
}

/**
 * 각도 부채꼴이 놓인 면의 법선 (내 뼈 방향 × 코치 뼈 방향, 단위벡터). 이 방향에서 보면 부채꼴이 정면으로 보인다.
 * 두 뼈가 거의 나란하면(부채꼴이 없으면) null
 */
export function wedgeNormal(
  student: Vec3[],
  studentNames: string[],
  coach: Vec3[],
  coachNames: string[],
  bone: string,
): Vec3 | null {
  const mine = wedgeJoints(studentNames, bone);
  const theirs = wedgeJoints(coachNames, bone);
  if (!mine || !theirs || !student[mine[1]] || !coach[theirs[1]]) return null;
  const u = direction(student, mine);
  const w = direction(coach, theirs);
  const n: Vec3 = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
  const len = Math.hypot(...n);
  return len < 0.05 ? null : [n[0] / len, n[1] / len, n[2] / len];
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
 * 편차를 보여줄 순간 (멈췄을 때 부채꼴을 그리고, 구간 · 카드를 누르면 여기로 간다) = 구간의 첫 프레임과
 * 마지막 프레임 중 그 뼈가 코치와 더 다른 쪽. 하강이면 끝(바닥), 상승이면 시작(바닥)이 된다.
 *
 * 재생 순서(백엔드 step6)는 구간마다 두 사람을 같이 출발시키고, 각자 제 빠르기로 움직이다 먼저 끝난 쪽이 기다린다.
 * 그래서 두 사람이 같은 체크포인트 자세에 있는 것은 구간의 양 끝뿐이고, 그 사이 프레임의 차이에는 빠르기 차이가
 * 섞인다 (먼저 내려간 코치와 아직 내려가는 나를 비교하게 된다. 테스트 쌍의 첫 하강, 왼쪽 허벅지: 중간 48°, 끝 24°,
 * 점수 21°). 채점(angleDiffDeg)은 같은 진행 지점끼리 비교해서 빠르기와 상관없고, 구간 양 끝에서는 두 비교가 같아진다.
 * student · coach 는 같은 재생 순서로 온다 (frameMap.coachFrame[k] = k).
 */
export function guidanceFrame(
  segment: Segment,
  bone: string,
  student: SkeletonSequence,
  coach: SkeletonSequence,
  fps: number,
): number | null {
  if (!segment.studentRange) return null;
  const joints = boneJoints(student.jointNames, bone);
  const coachJoints = boneJoints(coach.jointNames, bone);
  const n = Math.min(student.frames.length, coach.frames.length);
  if (!joints || !coachJoints || n === 0) return null;
  const first = Math.min(n - 1, Math.max(0, Math.round(segment.studentRange[0] * fps)));
  const last = Math.min(n - 1, Math.max(first, Math.round(segment.studentRange[1] * fps) - 1));
  const at = (k: number) => boneAngle(student.frames[k], coach.frames[k], joints, coachJoints);
  return at(last) >= at(first) ? last : first;
}
