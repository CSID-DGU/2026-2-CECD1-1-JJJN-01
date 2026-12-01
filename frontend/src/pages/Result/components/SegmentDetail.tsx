import { Badge } from '@/components/Badge';
import type { BoneDeviation, Segment } from '@/types/analysis';
import type { ExerciseType } from '@/types/exercise';
import { cn } from '@/utils/cn';
import { deviationCue, isDepthDeviation, severity } from '@/utils/guidance';
import { formatDegrees, formatRange, formatRatio, formatSeconds } from '@/utils/format';
import {
  DIRECTION_LABEL,
  hasPoseGap,
  segmentStatus,
  STATUS_LABEL,
  STATUS_TONE,
  TIMING_LABEL,
  TIMING_TONE,
} from '@/utils/segments';
import { boneLabel } from '@/utils/skeleton';

interface SegmentDetailProps {
  segment: Segment;
  exercise: ExerciseType;
  /** 이 구간에서 안내하는 편차 (utils/guidance guidedDeviations). 나머지는 회색으로 목록에만 */
  guided: BoneDeviation[];
}

/** 타임라인에서 고른(또는 재생 중인) 구간의 판정 · 자세 · 빠르기 */
export function SegmentDetail({ segment, exercise, guided }: SegmentDetailProps) {
  const { timing, hold, studentRange } = segment;
  // 고칠 말 (같은 말은 한 번만: 양쪽 허벅지 → "더 깊이 앉으세요")
  const cues = [...new Set(guided.map((d) => deviationCue(exercise, d).title))];
  const isGuided = (d: BoneDeviation) => guided.some((g) => g.bone === d.bone);
  // 상승 구간의 허벅지 차이처럼 하강에서 안내하는 깊이 차이
  const depthElsewhere = segment.deviations.some((d) => !isGuided(d) && isDepthDeviation(d));
  const status = segmentStatus(segment);
  const poseGap = hasPoseGap(segment);

  return (
    <div className="rounded-card border border-line p-4">
      <div className="flex items-center gap-2">
        <span className="text-[16px] font-bold text-ink">{segment.label}</span>
        {/* 같은 동작(match)이면 자세와 빠르기를 따로, 아니면 구조 판정 하나 */}
        {segment.verdict === 'match' ? (
          <>
            <Badge tone={poseGap ? 'warn' : 'good'}>{poseGap ? '자세 차이' : '자세 같음'}</Badge>
            {timing && (
              <Badge tone={TIMING_TONE[timing.label]}>
                빠르기 {TIMING_LABEL[timing.label]}
                {timing.label !== 'ok' && ` ${formatRatio(timing.ratio)}`}
              </Badge>
            )}
          </>
        ) : (
          <Badge tone={STATUS_TONE[status]}>{STATUS_LABEL[status]}</Badge>
        )}
      </div>

      {/* studentRange 는 원본 영상이 아니라 위 뷰어 · 타임라인과 같은 재생 시간축의 시각이다 */}
      {(studentRange || hold) && (
        <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-[13px]">
          {studentRange && (
            <>
              <dt className="text-ink-faint">재생 구간</dt>
              <dd className="text-ink-muted tabular-nums">{formatRange(studentRange)}</dd>
            </>
          )}
          {hold && (
            <>
              <dt className="text-ink-faint">멈춤</dt>
              <dd className="text-ink-muted tabular-nums">
                코치 {formatSeconds(hold.coachSec, 2)} · 나 {formatSeconds(hold.userSec, 2)}
              </dd>
            </>
          )}
        </dl>
      )}

      {segment.verdict === 'missing' && (
        <p className="mt-3 text-[13px] leading-relaxed text-ink-muted">코치는 이 구간을 거치는데 내 동작에는 없어요.</p>
      )}
      {segment.verdict === 'extra' && (
        <p className="mt-3 text-[13px] leading-relaxed text-ink-muted">코치 동작에는 없는 움직임이 끼어 있어요.</p>
      )}

      {segment.deviations.length > 0 && (
        <div className="mt-3 border-t border-line pt-3">
          {cues.length > 0 && <p className="mb-2 text-[15px] font-bold text-ink">{cues.join(' · ')}</p>}
          {depthElsewhere && (
            <p className="mb-2 text-[13px] leading-relaxed text-ink-muted">
              덜 앉은 채로 올라와서 생긴 차이예요. 앉는 깊이는 하강 구간에서 안내해요.
            </p>
          )}
        </div>
      )}
      {segment.deviations.length > 0 && (
        <ul className="flex flex-col gap-1.5">
          {segment.deviations.map((d) => (
            <li key={d.bone} className="flex items-center justify-between text-[13px]">
              <span className="flex items-center gap-2 text-ink">
                <span
                  className={cn(
                    'size-2 rounded-full',
                    !isGuided(d) ? 'bg-ink-faint' : severity(d.angleDiffDeg) === 'bad' ? 'bg-bad' : 'bg-warn',
                  )}
                  aria-hidden="true"
                />
                {boneLabel(d.bone)}
              </span>
              <span className="text-ink-muted tabular-nums">
                {/* 각도는 구간에서 가장 크게 달랐던 순간의 값 (구간 내내 그만큼 다른 게 아니다) */}
                {d.direction
                  ? `가장 클 때 코치보다 ${DIRECTION_LABEL[d.direction]} ${formatDegrees(d.angleDiffDeg)}`
                  : `가장 클 때 코치와 ${formatDegrees(d.angleDiffDeg)} 차이`}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
