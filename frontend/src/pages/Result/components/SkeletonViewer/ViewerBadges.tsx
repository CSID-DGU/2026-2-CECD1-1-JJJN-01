import { Badge } from '@/components/Badge';
import type { Segment } from '@/types/analysis';
import { segmentCue } from '@/utils/guidance';

interface ViewerBadgesProps {
  segment: Segment;
  /** 부채꼴을 그리는 중이면 범례(초록 = 코치와 벌어진 각도)를 함께 보여준다 */
  showLegend: boolean;
}

/** 3D 뷰어 왼쪽 아래: 이 구간의 타이밍 · 판정을 고칠 말로 (자세는 부채꼴이 맡는다) */
export function ViewerBadges({ segment, showLegend }: ViewerBadgesProps) {
  const cue = segmentCue(segment);
  if (!cue && !showLegend) return null;
  return (
    <div className="pointer-events-none absolute bottom-3 left-3 z-10 flex flex-col items-start gap-1.5">
      {showLegend && (
        <span className="flex items-center gap-1.5 rounded-full bg-surface/90 px-2.5 py-1 text-[12px] font-semibold text-ink-muted">
          <span className="size-2.5 rounded-full bg-good" aria-hidden="true" />
          초록 부채꼴 = 코치와 벌어진 각도
        </span>
      )}
      {cue && (
        <Badge tone={cue.severity} className="h-auto py-1 text-[13px]">
          {cue.title}
          <span className="ml-1.5 font-medium opacity-80">{cue.detail}</span>
        </Badge>
      )}
    </div>
  );
}
