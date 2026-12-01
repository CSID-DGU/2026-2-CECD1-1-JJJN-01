/**
 * 3D 뷰어 무대 색 (회색 벽 → 수평선 → 밝은 바닥). Stage 의 셰이더와 바깥 틀의 CSS 배경이 같이 쓴다
 * (캔버스가 뜨기 전 한 순간에도 같은 색이 보이게).
 */
export const STAGE_COLORS = { top: '#a9b0b8', horizon: '#cfd4d9', floor: '#e2e5e9' } as const;

export const STAGE_CSS = `linear-gradient(to bottom, ${STAGE_COLORS.top}, ${STAGE_COLORS.horizon} 70%)`;
