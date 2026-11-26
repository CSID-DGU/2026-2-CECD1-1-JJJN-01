import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, OrbitControls } from '@react-three/drei';
import type { BoneDeviation, FrameMapKind, Segment, SkeletonSequence, Vec3 } from '@/types/analysis';
import type { ExerciseType } from '@/types/exercise';
import { boneJoints, deviationCue, feetOffset, guideArrows, moveBy, SEVERITY_HEX, severity } from '@/utils/guidance';
// import { WAITING_LABEL } from '@/utils/segments'; // "나만/코치만 움직이는 중" 문구 숨김
import { computeBounds, resolveBones, sampleFrame } from '@/utils/skeleton';
import { cn } from '@/utils/cn';
import { CameraFocus } from './CameraFocus';
import { GuidanceArrows } from './GuidanceArrows';
import { SkeletonMesh } from './SkeletonMesh';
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
   * (utils/guidance guidedDeviations). 그 뼈는 늘 심각도 색으로 칠하고, showArrows(멈췄을 때)면 고칠 방향
   * 화살표와 문구까지 그린다.
   */
  guidance?: { segment: Segment; deviations: BoneDeviation[]; exercise: ExerciseType; showArrows: boolean };
  /** 바뀌면 첫 번째 화살표의 관절 쪽으로 카메라를 당긴다. null 이면 몸 전체가 보이는 거리로 돌아간다 */
  focusKey?: string | null;
  layout: ViewerLayout;
  onLayoutChange: (layout: ViewerLayout) => void;
  /** 첫 시점: 몸 → 카메라 단위벡터 (AnalysisResult.viewDirection). 없으면 비스듬한 기본 시점 */
  viewDirection?: Vec3;
  /** 바깥 틀. 높이를 정해 주면 그림 영역이 남은 높이를 채운다 (기본: 폭에 맞춘 정사각형) */
  className?: string;
}

/** CSS 토큰과 같은 값. (three.js 재질에는 CSS 변수를 못 쓴다) */
const COLOR_COACH = '#2f5bea';
const COLOR_ME = '#f2653a';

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

  const sideOffset = layout === 'side' ? bounds.size * 0.45 : 0;
  const { center, size } = bounds;
  // 기본 시점과 같은 거리(약 2.3 × size)에서, 영상 카메라 방향이 있으면 그쪽에서 본다
  const [dx, dy, dz] = viewDirection ?? [1.2 / 2.27, 0.35 / 2.27, 1.9 / 2.27];
  const distance = size * 2.27;
  const cameraPosition: [number, number, number] = [
    center[0] + dx * distance,
    center[1] + dy * distance,
    center[2] + dz * distance,
  ];
  // 겹쳐 보기에서는 코치를 얇고 반투명하게 그려서 내 스켈레톤(과 빨간 뼈)이 앞에 읽히게 한다
  const coachGhost = layout === 'overlay';

  // 가이던스: 차이 큰 뼈 색, 빠진 동작(코치만 함)이면 나를 · 추가 동작(나만 함)이면 코치를 흐리게
  const segment = guidance?.segment;
  const deviations = guidance?.deviations ?? [];
  const highlights = Object.fromEntries(deviations.map((d) => [d.bone, SEVERITY_HEX[severity(d.angleDiffDeg)]]));
  const arrows = guidance?.showArrows ? guideArrows(deviations) : [];
  const dimStudent = segment?.verdict === 'missing';
  const dimCoach = segment?.verdict === 'extra';

  const studentJoints = student.frames[studentFrame] ?? student.frames[0] ?? [];
  // 코치를 내 발 위에 세운다 (오버레이 영상과 같은 기준). 그래야 두 골반 · 무릎의 차이가 곧 "어디로 옮기면 되는지" 다
  const coachRaw = sampleFrame(coach, coachFrame);
  const coachJoints = moveBy(coachRaw, feetOffset(studentJoints, student.jointNames, coachRaw, coach.jointNames));

  // 카메라를 당길 점: 첫 화살표의 내 관절 (옮길 관절, 또는 돌릴 뼈의 시작 관절). 나란히 보기면 내 쪽으로 옮긴 위치
  const first = arrows[0];
  const anchor = !first
    ? undefined
    : first.kind === 'move'
      ? studentJoints[student.jointNames.indexOf(first.joint)]
      : studentJoints[boneJoints(student.jointNames, first.deviation.bone)?.[0] ?? -1];
  const focusPoint: Vec3 | null = anchor ? [anchor[0], anchor[1], anchor[2] + sideOffset] : null;
  const home = useMemo(() => ({ target: center, distance }), [center, distance]);

  return (
    <div className={cn('flex flex-col overflow-hidden rounded-card bg-page', className)}>
      <div className="flex items-center justify-between px-3 pt-3">
        <div className="flex items-center gap-3 text-[12px] font-semibold">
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
          className="flex rounded-full bg-surface p-0.5 text-[12px] font-semibold"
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
        {segment && <ViewerBadges segment={segment} showLegend={arrows.length > 0} />}
        <Canvas camera={{ position: cameraPosition, fov: 35, near: 0.05, far: 50 }} dpr={[1, 2]}>
          <ambientLight intensity={0.9} />
          <directionalLight position={[3, 5, 4]} intensity={0.9} />
          <directionalLight position={[-3, 2, -2]} intensity={0.3} />

          <Grid
            position={[0, 0, 0]}
            args={[6, 6]}
            cellSize={0.25}
            cellThickness={0.6}
            cellColor="#d9dee4"
            sectionSize={1}
            sectionThickness={1}
            sectionColor="#c5ccd4"
            fadeDistance={9}
            fadeStrength={1}
          />

          <group position={[0, 0, -sideOffset]}>
            <SkeletonMesh
              joints={coachJoints}
              bones={coachBones}
              color={COLOR_COACH}
              opacity={dimCoach ? 0.18 : dimStudent ? 1 : coachGhost ? 0.45 : 1}
              jointRadius={coachGhost ? 0.02 : undefined}
              boneRadius={coachGhost ? 0.011 : undefined}
            />
          </group>
          <group position={[0, 0, sideOffset]}>
            <SkeletonMesh
              joints={studentJoints}
              bones={studentBones}
              color={COLOR_ME}
              highlights={highlights}
              opacity={dimStudent ? 0.25 : 1}
            />
            {arrows.length > 0 && guidance && (
              <GuidanceArrows
                student={studentJoints}
                coach={coachJoints}
                jointNames={student.jointNames}
                coachJointNames={coach.jointNames}
                arrows={arrows}
                label={deviationCue(guidance.exercise, arrows[0].deviation).title}
              />
            )}
          </group>

          <OrbitControls
            makeDefault
            target={[center[0], center[1], center[2]]}
            enablePan={false}
            minDistance={size * 0.45}
            maxDistance={size * 5}
            maxPolarAngle={Math.PI * 0.55}
          />
          <CameraFocus focusKey={focusPoint ? focusKey : null} point={focusPoint} home={home} />
        </Canvas>
      </div>
    </div>
  );
}
