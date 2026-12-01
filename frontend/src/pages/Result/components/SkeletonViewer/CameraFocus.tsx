import { useEffect, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import type { Vec3 } from '@/types/analysis';

/** OrbitControls(makeDefault) 에서 쓰는 것만 */
interface Controls {
  target: THREE.Vector3;
  update: () => void;
}

interface CameraFocusProps {
  /** 바뀔 때마다 한 번 움직인다. point 가 없으면 처음 화면(home)으로 */
  focusKey: string;
  /** 다가갈 점 (예: 고칠 관절). 없으면 home 으로 */
  point: Vec3 | null;
  home: { target: Vec3; distance: number };
  /** 다가갈 때 거리 = home.distance × zoom */
  zoom?: number;
  /** 다가갈 때 보는 중심 = home.target 에서 point 쪽으로 이만큼 (1 = point). 몸 전체가 화면에 남게 반쯤만 */
  lean?: number;
  /**
   * 다가갈 때 이 방향(의 지금 카메라 쪽)에서 본다. 예: 각도 부채꼴의 법선 → 부채꼴이 정면으로.
   * 너무 수평이면 조금 위에서 내려다보게 한다. 없으면 보는 방향은 그대로
   */
  face?: Vec3 | null;
}

/** face 로 돌 때 카메라 높이의 최소 (단위벡터의 y. 0.35 ≈ 19° 위에서) */
const MIN_FACE_Y = 0.35;

const DURATION_SEC = 0.6;

/**
 * 가이던스를 볼 때 고칠 관절 쪽으로 카메라를 부드럽게 당긴다 (보는 방향은 그대로, 거리와 중심만).
 * 머리 · 발이 잘리지 않게 조금만 다가가고, 중심도 관절 쪽으로 반쯤만 옮긴다.
 * point 가 없어지면(재생하거나 다른 프레임으로 옮기면) 몸 전체가 보이는 처음 거리로 돌아간다.
 */
export function CameraFocus({ focusKey, point, home, zoom = 0.78, lean = 0.55, face = null }: CameraFocusProps) {
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as unknown as Controls | null;
  const last = useRef<string | undefined>(undefined);
  const anim = useRef<{
    fromT: THREE.Vector3;
    toT: THREE.Vector3;
    fromP: THREE.Vector3;
    toP: THREE.Vector3;
    t: number;
  } | null>(null);

  useEffect(() => {
    if (!controls || last.current === focusKey) return;
    const first = last.current === undefined;
    last.current = focusKey;
    const close = point !== null;
    if (first && !close) return; // 처음 화면은 그대로
    const toT = new THREE.Vector3(...home.target);
    if (close) toT.lerp(new THREE.Vector3(...point), lean);
    const dir = camera.position.clone().sub(controls.target).normalize();
    if (close && face) {
      const n = new THREE.Vector3(...face);
      if (n.dot(dir) < 0) n.negate();
      n.y = Math.max(n.y, MIN_FACE_Y);
      dir.copy(n.normalize());
    }
    const toP = toT.clone().add(dir.multiplyScalar(close ? home.distance * zoom : home.distance));
    anim.current = { fromT: controls.target.clone(), toT, fromP: camera.position.clone(), toP, t: 0 };
  }, [focusKey, point, home, zoom, lean, face, camera, controls]);

  useFrame((_, dt) => {
    const a = anim.current;
    if (!a || !controls) return;
    a.t = Math.min(1, a.t + dt / DURATION_SEC);
    const e = 1 - (1 - a.t) ** 3; // ease-out
    controls.target.lerpVectors(a.fromT, a.toT, e);
    camera.position.lerpVectors(a.fromP, a.toP, e);
    controls.update();
    if (a.t >= 1) anim.current = null;
  });

  return null;
}
