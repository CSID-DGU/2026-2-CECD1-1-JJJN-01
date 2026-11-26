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
  /** 바뀔 때마다 한 번 움직인다. null 이면 처음 화면(home)으로 */
  focusKey: string | null;
  /** 다가갈 점 (예: 고칠 관절). 없으면 home 으로 */
  point: Vec3 | null;
  home: { target: Vec3; distance: number };
  /** 다가갈 때 거리 = home.distance × zoom */
  zoom?: number;
}

const DURATION_SEC = 0.6;

/**
 * 가이던스를 볼 때 고칠 관절 쪽으로 카메라를 부드럽게 당긴다 (보는 방향은 그대로, 거리와 중심만).
 * focusKey 가 null 이 되면(재생하거나 다른 프레임으로 옮기면) 몸 전체가 보이는 처음 거리로 돌아간다.
 */
export function CameraFocus({ focusKey, point, home, zoom = 0.5 }: CameraFocusProps) {
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as unknown as Controls | null;
  const last = useRef<string | null | undefined>(undefined);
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
    if (first && focusKey === null) return; // 처음 화면은 그대로
    const close = focusKey !== null && point !== null;
    const toT = new THREE.Vector3(...(close ? point : home.target));
    const dir = camera.position.clone().sub(controls.target).normalize();
    const toP = toT.clone().add(dir.multiplyScalar(close ? home.distance * zoom : home.distance));
    anim.current = { fromT: controls.target.clone(), toT, fromP: camera.position.clone(), toP, t: 0 };
  }, [focusKey, point, home, zoom, camera, controls]);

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
