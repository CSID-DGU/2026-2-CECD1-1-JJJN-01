import type { TakeawayItem } from '@/utils/guidance';
import { cn } from '@/utils/cn';

interface TakeawayListProps {
  items: TakeawayItem[];
  /** 누르면 그 구간의 가장 크게 달랐던 순간으로 */
  onSelect: (item: TakeawayItem) => void;
}

/**
 * "다음 운동 때 기억할 것". 모든 구간에서 가장 크게 달랐던 것부터 몇 개만, 몸으로 옮길 수 있는 말로.
 * 누르면 영상 · 3D 가 그 순간으로 가서 화살표로 보여준다.
 */
export function TakeawayList({ items, onSelect }: TakeawayListProps) {
  if (items.length === 0) {
    return <p className="text-[14px] text-ink-muted">코치와 크게 다른 곳이 없어요. 지금처럼 하면 돼요.</p>;
  }
  return (
    <ol className="grid grid-cols-3 gap-3">
      {items.map((item, i) => (
        <li key={item.key}>
          <button
            type="button"
            onClick={() => onSelect(item)}
            className="group flex h-full w-full flex-col items-start gap-2 rounded-card border border-line p-4 text-left transition-colors hover:border-ink-faint hover:bg-page"
          >
            <span
              className={cn(
                'flex size-6 items-center justify-center rounded-full text-[12px] font-bold text-white',
                item.severity === 'bad' ? 'bg-bad' : 'bg-warn',
              )}
            >
              {i + 1}
            </span>
            <span className="text-[16px] font-bold text-ink">{item.title}</span>
            <span className="text-[13px] leading-relaxed text-ink-muted">{item.detail}</span>
            <span className="mt-auto pt-1 text-[12px] font-semibold text-coach group-hover:underline">
              그 순간 보기
            </span>
          </button>
        </li>
      ))}
    </ol>
  );
}
