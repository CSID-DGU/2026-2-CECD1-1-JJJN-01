import { useCallback, useMemo, useRef, useState } from 'react';
import { Navigate, useNavigate } from 'react-router';
import { SectionHeading } from '@/components/SectionHeading';
import { EXERCISE_BY_ID } from '@/constants/exercises';
import { ROUTES } from '@/constants/routes';
import { useAnalysis } from '@/context/useAnalysis';
import { useFramePlayer } from '@/hooks/useFramePlayer';
import type { Segment } from '@/types/analysis';
import { guidanceFrame, guidedDeviations, takeaways, type TakeawayItem } from '@/utils/guidance';
import { segmentAtTime } from '@/utils/segments';
import { secondsToFrame } from '@/utils/skeleton';
import { FeedbackPanel } from './components/FeedbackPanel';
import { OverlayVideo } from './components/OverlayVideo';
import { ResultHeader } from './components/ResultHeader';
import { SegmentTimeline } from './components/SegmentTimeline';
import { TakeawayList } from './components/TakeawayList';
import { FrameControls } from './components/SkeletonViewer/FrameControls';
import { SkeletonViewer, type ViewerLayout } from './components/SkeletonViewer';
import { ViewerPanel } from './components/ViewerPanel';

/**
 * 4단계: 결과 (넓은 화면 기준).
 * 왼쪽: 코치를 내 영상 위에 겹친 오버레이 영상. 오른쪽: 같은 프레임의 3D 뷰어 + 지금 구간의 상세.
 * 구간을 누르면 둘 다 그 구간으로 간다.
 * 아래: 재생 컨트롤 → 다음 운동 때 기억할 것 → 구간 타임라인 → 피드백.
 * 가이던스(PLAN.md 9): 멈췄을 때 3D 에 고칠 부위를 진하게. 코치와 벌어진 각도(부채꼴)는 두 사람이 같은 체크포인트 자세에
 * 있는 순간(구간의 시작이나 끝, utils/guidance guidanceFrame)에 멈췄을 때만 그리고, 구간 · 카드를 누르면 그 순간으로 간다.
 * 영상과 3D 는 재생 시계(player) 하나를 따른다.
 * 오버레이 영상이 없는 결과(overlayUrl 없음)는 왼쪽에 3D 뷰어를 그린다.
 */
export function ResultPage() {
  const navigate = useNavigate();
  const { result, reset } = useAnalysis();

  const fps = result?.student.fps ?? 30;
  const frameCount = result?.student.frames.length ?? 0;
  const player = useFramePlayer({ frameCount, fps });

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [layout, setLayout] = useState<ViewerLayout>('overlay');
  // 구간은 아래(타임라인 · 피드백)에서 누르므로, 누르면 영상과 3D 가 있는 위쪽으로 올라간다
  const stageRef = useRef<HTMLElement>(null);
  // 구간 · 카드로 이동한 순간: 3D 가 고칠 관절 쪽으로 다가간다. 재생하거나 다른 프레임으로 옮기면 풀린다
  const [focus, setFocus] = useState<{ key: string; frame: number } | null>(null);
  const jumps = useRef(0);

  const currentSec = player.frame / fps;
  const playingSegment = useMemo(
    () => (result ? segmentAtTime(result.segments, currentSec) : null),
    [result, currentSec],
  );

  // 구간으로 이동: 차이 큰 뼈가 있으면 그 뼈를 보여줄 순간(guidanceFrame), 없으면 구간 시작.
  // bone 이 null 이면 (타이밍 · 판정을 보러 온 경우) 뼈와 상관없이 구간 시작
  const jumpToSegment = useCallback(
    (segment: Segment, bone?: string | null) => {
      setSelectedId(segment.id);
      stageRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      player.pause();
      // 보여줄 편차: 카드가 가리키는 뼈, 없으면 이 구간에서 안내하는 첫 편차 (bone === null: 편차 없이 구간 시작)
      const deviation =
        !result || bone === null
          ? undefined
          : bone
            ? segment.deviations.find((d) => d.bone === bone)
            : guidedDeviations(segment, result.coachRetargeted, fps)[0];
      const focus = deviation?.bone;
      const peak =
        result && deviation
          ? guidanceFrame(segment, deviation.bone, result.student, result.coachRetargeted, fps)
          : null;
      const frame =
        peak ?? (segment.studentRange ? secondsToFrame(segment.studentRange[0], fps, frameCount) : player.frame);
      player.seek(frame);
      jumps.current += 1;
      setFocus(peak !== null ? { key: `${segment.id}:${focus}:${jumps.current}`, frame } : null);
    },
    [player, fps, frameCount, result],
  );
  const notes = useMemo(
    () =>
      result
        ? takeaways(result.segments, result.exercise, 3, {
            student: result.student,
            coach: result.coachRetargeted,
            fps: result.student.fps,
          })
        : [],
    [result],
  );

  if (!result) return <Navigate to={ROUTES.home} replace />;

  const { segments, student, coachRetargeted, overlayUrl } = result;
  const exerciseName = EXERCISE_BY_ID[result.exercise].name;

  // 재생 중엔 재생 위치의 구간을, 멈췄을 땐 고른 구간(없으면 재생 위치의 구간)을 보여준다
  const selectedSegment = selectedId ? (segments.find((s) => s.id === selectedId) ?? null) : null;
  // 고른 구간은 재생 위치가 그 안에 있을 때만 (재생해서 다른 구간으로 넘어간 뒤 멈추면 그 구간의 가이던스를 보여준다)
  const selectedHere =
    selectedSegment &&
    (!selectedSegment.studentRange ||
      (currentSec >= selectedSegment.studentRange[0] && currentSec < selectedSegment.studentRange[1]));
  const activeSegment = player.isPlaying ? playingSegment : selectedHere ? selectedSegment : playingSegment;
  const guided = activeSegment ? guidedDeviations(activeSegment, coachRetargeted, fps) : [];
  // 부채꼴은 멈췄을 때, 첫 편차를 보여줄 순간에만. 그 밖의 프레임은 코치와 나의 빠르기 차이가 각도에 섞인다
  const wedgeFrame =
    activeSegment && guided[0] ? guidanceFrame(activeSegment, guided[0].bone, student, coachRetargeted, fps) : null;

  // 두 스켈레톤은 같은 길이의 재생 순서로 온다. 재생 프레임마다 그릴 코치 프레임과
  // 누가 움직이는지는 백엔드가 frameMap 으로 정해 준다
  const coachFrame = result.frameMap.coachFrame[player.frame] ?? player.frame;
  const frameKind = result.frameMap.kind[player.frame] ?? 'together';
  // 타임라인의 축 길이. 프레임 k 는 [k, k + 1) / fps 를 차지하고, 마지막 구간은 frameCount / fps 에서 끝난다
  const totalSec = frameCount / fps;

  const viewer = (
    <SkeletonViewer
      student={student}
      coach={coachRetargeted}
      studentFrame={player.frame}
      coachFrame={coachFrame}
      frameKind={frameKind}
      guidance={
        activeSegment
          ? {
              segment: activeSegment,
              deviations: guided,
              exercise: result.exercise,
              showGuide: !player.isPlaying,
              showWedge: !player.isPlaying && wedgeFrame === player.frame,
            }
          : undefined
      }
      focusKey={focus && !player.isPlaying && player.frame === focus.frame ? focus.key : null}
      layout={layout}
      onLayoutChange={setLayout}
      viewDirection={result.viewDirection}
      className="h-full"
    />
  );

  return (
    <>
      <ResultHeader
        title={`${exerciseName} 분석 결과`}
        onBack={() => navigate(ROUTES.upload)}
        onRetry={() => navigate(ROUTES.upload)}
        onHome={() => {
          reset();
          navigate(ROUTES.home);
        }}
      />

      <main className="flex flex-1 flex-col gap-10 pt-4 pb-16">
        <section ref={stageRef} className="flex scroll-mt-20 flex-col gap-4">
          {/* 영상(세로)은 높이에 맞춰 폭이 정해지고, 오른쪽 칸이 남은 폭을 채운다 */}
          <div className="flex h-[min(72vh,760px)] min-h-[480px] gap-6">
            {overlayUrl ? (
              <OverlayVideo src={overlayUrl} player={player} fps={fps} className="h-full w-auto max-w-[55%]" />
            ) : (
              <div className="aspect-square h-full">{viewer}</div>
            )}
            <div className="min-w-0 flex-1">
              <ViewerPanel
                segment={activeSegment}
                guided={guided}
                exercise={result.exercise}
                viewer={overlayUrl ? viewer : undefined}
                summary={result.feedback?.summary}
              />
            </div>
          </div>
          <FrameControls player={player} fps={fps} frameCount={frameCount} />
          <p className="text-[12px] text-ink-faint">
            {overlayUrl ? '영상 속 파란 몸이 내 체형으로 옮긴 코치예요. ' : ''}
            3D 에서 멈추면 고칠 부위를 진하게 보여줘요. 코치와 벌어진 각도(초록 부채꼴)는 바닥처럼 동작이 바뀌는 순간에
            보여요. 아래 카드나 구간을 누르면 그 순간으로 가요.
          </p>
        </section>

        <section>
          <SectionHeading
            title="다음 운동 때 기억할 것"
            description="코치와 가장 크게 달랐던 순서예요. 누르면 3D 에서 그 순간을 보여줘요"
          />
          <TakeawayList
            items={notes}
            onSelect={(item: TakeawayItem) => {
              const segment = segments.find((s) => s.id === item.segmentId);
              if (segment) jumpToSegment(segment, item.bone ?? null);
            }}
          />
        </section>

        <section>
          <SectionHeading title="구간별로 보기" description="누르면 영상과 3D 가 그 구간으로 이동해요" />
          <SegmentTimeline
            segments={segments}
            totalSec={totalSec}
            currentSec={currentSec}
            selectedId={activeSegment?.id ?? null}
            onSelect={jumpToSegment}
          />
        </section>

        <section className="max-w-[820px]">
          <SectionHeading title="코치 피드백" />
          <FeedbackPanel
            feedback={result.feedback}
            segments={segments}
            onJump={(id) => {
              const segment = segments.find((s) => s.id === id);
              if (segment) jumpToSegment(segment);
            }}
          />
        </section>
      </main>
    </>
  );
}
