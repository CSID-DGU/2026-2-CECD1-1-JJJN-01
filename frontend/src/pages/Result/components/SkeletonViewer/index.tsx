import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import * as THREE from 'three';
import type { RenderItem } from 'three';
import { OrbitControls } from '@react-three/drei';
import type { BoneDeviation, FrameMapKind, Segment, SkeletonSequence, Vec3 } from '@/types/analysis';
import type { ExerciseType } from '@/types/exercise';
import { ankleMid, deviationCue, feetOffset, moveBy, wedgeJoints, wedgeNormal } from '@/utils/guidance';
// import { WAITING_LABEL } from '@/utils/segments'; // "나만/코치만 움직이는 중" 문구 숨김
import { computeBounds, resolveBones, sampleFrame, screenRight } from '@/utils/skeleton';
import { cn } from '@/utils/cn';
import { AngleWedges } from './AngleWedges';
import { CameraFocus } from './CameraFocus';
import { SkeletonMesh } from './SkeletonMesh';
import { Stage } from './Stage';
import { STAGE_CSS } from './stageColors';
import { ViewerBadges } from './ViewerBadges';

export type ViewerLayout = 'overlay' | 'side';

interface SkeletonViewerProps {
  student: SkeletonSequence;
  coach: SkeletonSequence;
  studentFrame: number;
  /** frameMap.coachFrame. 소수가 오면 앞뒤 프레임을 보간해서 그린다 */
  coachFrame: number;
  /** 이 프레임에서 누가 움직이는지 (frameMap.kind). 한쪽만 움직이면 뷰어 위에 알려 준다 */
  frameKind: FrameMapKind;
  /**
   * 동작 가이던스 (PLAN.md 9). segment: 지금 보여줄 구간, deviations: 그 구간에서 안내할 편차
   * (utils/guidance guidedDeviations). showGuide(멈췄을 때)면 그 뼈를 두 사람 모두 진하게 한다.
   * showWedge 면 첫 편차의 두 뼈 사이 각도(부채꼴)와 문구를 그린다: 두 사람이 같은 체크포인트 자세에 있는
   * 순간에만 (utils/guidance guidanceFrame). 다른 프레임의 각도에는 빠르기 차이가 섞인다.
   */
  guidance?: {
    segment: Segment;
    deviations: BoneDeviation[];
    exercise: ExerciseType;
    showGuide: boolean;
    showWedge: boolean;
  };
  /** 바뀌면 첫 번째 부채꼴의 중심 관절 쪽으로 카메라를 당긴다. null 이면 몸 전체가 보이는 거리로 돌아간다 */
  focusKey?: string | null;
  layout: ViewerLayout;
  onLayoutChange: (layout: ViewerLayout) => void;
  /** 첫 시점: 몸 → 카메라 단위벡터 (AnalysisResult.viewDirection). 없으면 비스듬한 기본 시점 */
  viewDirection?: Vec3;
  /** 바깥 틀. 높이를 정해 주면 그림 영역이 남은 높이를 채운다 (기본: 폭에 맞춘 정사각형) */
  className?: string;
}

const FOV = 35;
/** 몸 → 카메라 기본 방향 (영상 카메라 방향이 없을 때): 오른쪽 앞에서 조금 위 */
const DEFAULT_VIEW: Vec3 = [0.53, 0.15, 0.83];
/** 처음 화면에서 바닥 ~ 머리 높이에 더하는 여유 (1.4 = 위아래 20% 씩. 카메라 쪽 몸은 원근으로 더 커 보인다) */
const HOME_MARGIN = 1.4;
/** 머리 관절 위로 머리 공이 나오는 높이 (SkeletonMesh HEAD_RADIUS 의 약 1.5 배) */
const HEAD_TOP_M = 0.15;
/** 나란히 보기는 두 사람이 다 들어오게 조금 더 멀리 */
const SIDE_ZOOM_OUT = 1.2;

/** CSS 토큰과 같은 값. (three.js 재질에는 CSS 변수를 못 쓴다) */
const COLOR_COACH = '#2f5bea';
const COLOR_ME = '#f2653a';
/**
 * 두 사람 다 반투명. 지금 보는 부위(focus)만 진하게 (SkeletonMesh FOCUS_OPACITY).
 * 나를 조금 더 진하게 해서 겹친 곳에서 내 몸이 먼저 읽히게
 */
const ME_OPACITY = 0.55;
const COACH_OPACITY = 0.45;
/** 한쪽만 움직이는 구간(빠진 동작 · 코치에게 없는 동작)에서 서 있는 쪽 */
const DIM_OPACITY = 0.15;

/**
 * 투명 물체를 앞에서 뒤로 그린다 (three 기본은 뒤에서 앞으로). renderOrder 가 같은 것끼리만 해당:
 * SkeletonMesh 는 스텐실로 한 사람 안에서 한 픽셀을 한 번만 칠하니, 가장 앞 면이 먼저 칠해져야 한다
 */
function frontToBack(a: RenderItem, b: RenderItem): number {
  return a.groupOrder - b.groupOrder || a.renderOrder - b.renderOrder || a.z - b.z || a.id - b.id;
}

/**
 * 3D 뷰어. 사용자(주황)와 리타겟팅된 코치(파랑)를 한 공간에 그린다.
 * 겹쳐 보기 / 나란히 보기 전환, 드래그로 회전.
 */
export function SkeletonViewer({
  student,
  coach,
  studentFrame,
  coachFrame,
  // frameKind, // "나만/코치만 움직이는 중" 문구 숨김
  guidance,
  focusKey = null,
  layout,
  onLayoutChange,
  viewDirection,
  className,
}: SkeletonViewerProps) {
  const studentBones = useMemo(() => resolveBones(student.jointNames), [student.jointNames]);
  const coachBones = useMemo(() => resolveBones(coach.jointNames), [coach.jointNames]);
  const bounds = useMemo(() => computeBounds([student, coach]), [student, coach]);

  const { size } = bounds;
  // 영상 카메라 방향이 있으면 그쪽에서 본다
  const view: Vec3 = viewDirection ?? DEFAULT_VIEW;
  // 바닥: 발목 관절 아래 (발이 없어서 발목 높이만큼). 데이터의 y = 0 이 바닥이면 거의 0
  const floorY = Math.min(0, bounds.min[1] - 0.06);

  // 나란히 보기: 첫 시점의 화면 왼쪽에 코치, 오른쪽에 나. (돌려 봐도 같은 바닥 위의 두 자리)
  const right = screenRight(view);
  const side = layout === 'side' ? size * 0.42 : 0;
  const coachShift: Vec3 = [-right[0] * side, 0, -right[2] * side];
  const meShift: Vec3 = [right[0] * side, 0, right[2] * side];

  // 처음 화면: 내 두 발 가운데 위에서 몸 높이의 가운데를 보고, 바닥부터 머리까지(나란히면 두 사람) 여유 있게 들어오는 거리
  const homeTarget = useMemo<Vec3>(() => {
    const feet = ankleMid(student.frames[0] ?? [], student.jointNames) ?? bounds.center;
    return [feet[0], (floorY + bounds.max[1] + HEAD_TOP_M) / 2, feet[2]];
  }, [student, bounds, floorY]);
  const height = bounds.max[1] + HEAD_TOP_M - floorY;
  const fitDistance = ((height / 2) * HOME_MARGIN) / Math.tan(THREE.MathUtils.degToRad(FOV / 2));
  const distance = fitDistance * (layout === 'side' ? SIDE_ZOOM_OUT : 1);
  const home = useMemo(() => ({ target: homeTarget, distance }), [homeTarget, distance]);
  const cameraPosition: Vec3 = [
    homeTarget[0] + view[0] * distance,
    homeTarget[1] + view[1] * distance,
    homeTarget[2] + view[2] * distance,
  ];
  // 가이던스
  //  - 부채꼴: 이 구간에서 안내하는 가장 큰 편차의 뼈 하나, showWedge 일 때만 (두 사람이 같은 체크포인트 자세에
  //    있는 순간에 멈췄을 때). 숫자는 붙이지 않고 문구를 단다
  //  - 진하게(focus): 멈췄을 때만, 안내하는 뼈 전부를 두 사람 모두
  //  - 빠진 동작(코치만 함)이면 나를 · 코치에게 없는 동작(나만 함)이면 코치를 흐리게
  const segment = guidance?.segment;
  const deviations = guidance?.deviations ?? [];
  const dimStudent = segment?.verdict === 'missing';
  const dimCoach = segment?.verdict === 'extra';
  const focus = guidance?.showGuide ? deviations.map((d) => d.bone) : [];
  const wedgeBones = guidance?.showWedge && !dimStudent ? deviations.slice(0, 1).map((d) => d.bone) : [];

  const studentJoints = student.frames[studentFrame] ?? student.frames[0] ?? [];
  // 코치를 내 발 위에 세운다 (오버레이 영상과 같은 기준). 그래야 두 골반 · 무릎의 차이가 곧 "어디로 옮기면 되는지" 다
  const coachRaw = sampleFrame(coach, coachFrame);
  const coachJoints = moveBy(coachRaw, feetOffset(studentJoints, student.jointNames, coachRaw, coach.jointNames));

  // 카메라를 당길 점: 첫 부채꼴의 중심 관절. 나란히 보기면 내 쪽으로 옮긴 위치
  const anchor = focus[0] ? studentJoints[wedgeJoints(student.jointNames, focus[0])?.[0] ?? -1] : undefined;
  const focusPoint: Vec3 | null = anchor ? [anchor[0] + meShift[0], anchor[1], anchor[2] + meShift[2]] : null;
  // 구간 · 카드로 막 이동한 순간(focusKey)에만 다가간다. 재생하거나 다른 프레임으로 옮기면 처음 화면으로
  const focusing = focusPoint !== null && focusKey !== null;
  // 겹쳐 보기면 부채꼴이 정면으로 보이는 쪽으로 돈다. 나란히 보기는 처음 방향으로 (돌면 두 사람이 앞뒤로 겹친다)
  const face =
    layout === 'side'
      ? view
      : focus[0]
        ? wedgeNormal(studentJoints, student.jointNames, coachJoints, coach.jointNames, focus[0])
        : null;

  return (
    <div
      className={cn('relative flex flex-col overflow-hidden rounded-card', className)}
      style={{ background: STAGE_CSS }}
    >
      {/* 범례 · 보기 방식은 무대 위에 띄운다 */}
      <div className="pointer-events-none absolute inset-x-0 top-0 z-20 flex items-center justify-between p-3">
        <div className="flex items-center gap-3 rounded-full bg-surface/85 px-3 py-1.5 text-[12px] font-semibold shadow-sm backdrop-blur-sm">
          <span className="flex items-center gap-1.5 text-coach">
            <span className="size-2.5 rounded-full bg-coach" aria-hidden="true" />
            코치 (내 체형)
          </span>
          <span className="flex items-center gap-1.5 text-me">
            <span className="size-2.5 rounded-full bg-me" aria-hidden="true" />나
          </span>
        </div>
        <div
          role="radiogroup"
          aria-label="보기 방식"
          className="pointer-events-auto flex rounded-full bg-surface/85 p-0.5 text-[12px] font-semibold shadow-sm backdrop-blur-sm"
        >
          {(
            [
              ['overlay', '겹쳐 보기'],
              ['side', '나란히'],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              role="radio"
              aria-checked={layout === value}
              onClick={() => onLayoutChange(value)}
              className={cn(
                'rounded-full px-2.5 py-1 transition-colors',
                layout === value ? 'bg-ink text-white' : 'text-ink-muted',
              )}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className={cn('relative w-full touch-none', className ? 'min-h-0 flex-1' : 'aspect-square')}>
        {/* 한쪽이 서서 기다리는 구간이 멈춘 것처럼 보이지 않게. 일단 숨김 (다시 켤 때 아래 주석과 import · frameKind 를 되살린다. 이게 왜 필요한지 나중에 생각해보기)
        {frameKind !== 'together' && (
          <span className="pointer-events-none absolute bottom-3 left-3 z-10 flex items-center gap-1.5 rounded-full bg-surface/90 px-2.5 py-1 text-[12px] font-semibold text-ink-muted">
            <span
              className={cn('size-2 rounded-full', frameKind === 'coachAhead' ? 'bg-coach' : 'bg-me')}
              aria-hidden="true"
            />
            {WAITING_LABEL[frameKind]}
          </span>
        )}
        */}
        {segment && <ViewerBadges segment={segment} showLegend={wedgeBones.length > 0} />}
        {/* flat: 톤 매핑 없이 재질 색 = CSS 토큰 색 (조명 세기는 Stage 에서 거기에 맞춘다) */}
        {/* stencil: SkeletonMesh 가 한 사람 안에서 한 픽셀을 한 번만 칠하는 데 쓴다 */}
        <Canvas
          flat
          shadows
          gl={{ stencil: true }}
          onCreated={({ gl }) => gl.setTransparentSort(frontToBack)}
          camera={{ position: cameraPosition, fov: FOV, near: 0.05, far: 150 }}
          dpr={[1, 2]}
        >
          <Stage viewDirection={view} size={size} floorY={floorY} />

          <group position={coachShift}>
            <SkeletonMesh
              joints={coachJoints}
              bones={coachBones}
              color={COLOR_COACH}
              opacity={dimCoach ? DIM_OPACITY : COACH_OPACITY}
              focus={dimCoach ? undefined : focus}
              castShadow={!dimCoach}
              layer={1}
            />
          </group>
          <group position={meShift}>
            <SkeletonMesh
              joints={studentJoints}
              bones={studentBones}
              color={COLOR_ME}
              opacity={dimStudent ? DIM_OPACITY : ME_OPACITY}
              focus={dimStudent ? undefined : focus}
              castShadow={!dimStudent}
              layer={2}
            />
            {wedgeBones.length > 0 && guidance && (
              <AngleWedges
                student={studentJoints}
                coach={coachJoints}
                jointNames={student.jointNames}
                coachJointNames={coach.jointNames}
                bones={wedgeBones}
                label={deviationCue(guidance.exercise, deviations[0]).title}
              />
            )}
          </group>

          <OrbitControls
            makeDefault
            target={homeTarget}
            enablePan={false}
            minDistance={size * 0.45}
            maxDistance={size * 5}
            // 바닥 아래로는 내려가지 않게
            maxPolarAngle={Math.PI * 0.49}
          />
          {/* 다가갈 점이 없으면 처음 화면으로. 보기 방식을 바꿔도 (거리가 달라서) 처음 화면으로 다시 맞춘다 */}
          <CameraFocus
            focusKey={focusing ? `${focusKey}:${layout}` : `home:${layout}`}
            point={focusing ? focusPoint : null}
            home={home}
            face={face}
          />
        </Canvas>
      </div>
    </div>
  );
}
