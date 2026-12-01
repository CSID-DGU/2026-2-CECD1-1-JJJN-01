import { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import type { Vec3 } from '@/types/analysis';
import type { ResolvedBone } from '@/utils/skeleton';

interface SkeletonMeshProps {
  /** 이 프레임의 관절 위치 */
  joints: Vec3[];
  bones: ResolvedBone[];
  color: string;
  /** 몸 전체의 불투명도 (반투명) */
  opacity: number;
  /** 진하게 보여줄 뼈 이름 (지금 보는 부위). 나머지는 opacity 그대로 */
  focus?: string[];
  /** 바닥에 그림자를 떨어뜨린다 */
  castShadow?: boolean;
  /**
   * 한 사람의 번호 (1, 2, …, 사람마다 달라야 한다). 그리는 순서이자 스텐실 값:
   * 작은 번호부터 그리고, 같은 사람 안에서는 한 픽셀을 한 번만 칠한다
   */
  layer: number;
}

/** 부위별 뼈 반지름 (m). 좌우 접두어(left_ / right_)를 뺀 뼈 이름 (utils/skeleton BONES) */
const RADIUS: Record<string, number> = {
  torso: 0.05,
  head: 0.03,
  clavicle: 0.024,
  pelvis: 0.034,
  thigh: 0.043,
  shin: 0.033,
  upper_arm: 0.031,
  forearm: 0.025,
};
const DEFAULT_RADIUS = 0.03;
/** 머리 공: head 뼈(목 → 머리 관절) 끝에서 조금 더 나간 곳 */
const HEAD_RADIUS = 0.095;
/** 진하게 보여줄 뼈의 불투명도 */
const FOCUS_OPACITY = 0.92;

const UP = new THREE.Vector3(0, 1, 0);
const radiusOf = (bone: string) => RADIUS[bone.replace(/^(left|right)_/, '')] ?? DEFAULT_RADIUS;

/**
 * 스켈레톤 한 사람분: 부위마다 굵기가 다른 캡슐(원기둥 + 양 끝 공) + 머리 공. 몸 전체가 반투명이고,
 * focus 뼈만 진하게 그린다. 지오메트리는 반지름 1 · 길이 1 짜리 하나씩을 크기만 바꿔 쓴다.
 *
 * 반투명 캡슐은 서로 겹치는 곳(관절)이 두 번 칠해져 얼룩처럼 진해진다. 그래서 스텐실로 한 사람 안에서는
 * 한 픽셀을 한 번만 칠한다 (layer 값을 적고, 이미 그 값이면 건너뜀). 뷰어가 투명 물체를 앞에서 뒤로 그리므로
 * (index.tsx frontToBack) 먼저 칠해지는 것이 가장 앞 면이다.
 * 몸은 깊이를 쓰지 않아 다른 사람이 비쳐 보이고, 진한 뼈만 깊이를 써서 그 뒤의 반투명 몸을 가린다.
 */
export function SkeletonMesh({ joints, bones, color, opacity, focus, castShadow = false, layer }: SkeletonMeshProps) {
  const sphere = useMemo(() => new THREE.SphereGeometry(1, 24, 16), []);
  const cylinder = useMemo(() => new THREE.CylinderGeometry(1, 1, 1, 20, 1, true), []);
  const [body, strong] = useMemo(() => {
    const stencil = {
      stencilWrite: true,
      stencilRef: layer,
      stencilFunc: THREE.NotEqualStencilFunc,
      stencilZPass: THREE.ReplaceStencilOp,
    } as const;
    const make = (o: number, depthWrite: boolean) =>
      new THREE.MeshStandardMaterial({ color, roughness: 0.62, transparent: true, opacity: o, depthWrite, ...stencil });
    return [make(opacity, false), make(FOCUS_OPACITY, true)];
  }, [color, opacity, layer]);

  useEffect(
    () => () => {
      sphere.dispose();
      cylinder.dispose();
    },
    [sphere, cylinder],
  );
  useEffect(
    () => () => {
      body.dispose();
      strong.dispose();
    },
    [body, strong],
  );

  const focused = new Set(focus);
  const common = { castShadow, renderOrder: layer + 1 };
  const parts = [];
  for (const bone of bones) {
    const a = joints[bone.a];
    const b = joints[bone.b];
    if (!a || !b) continue;
    const r = radiusOf(bone.name);
    const material = focused.has(bone.name) ? strong : body;
    parts.push(
      <Bone key={`${bone.name}:bone`} a={a} b={b} r={r} geometry={cylinder} material={material} {...common} />,
      <mesh key={`${bone.name}:a`} geometry={sphere} material={material} position={a} scale={r} {...common} />,
      <mesh key={`${bone.name}:b`} geometry={sphere} material={material} position={b} scale={r} {...common} />,
    );
    if (bone.name === 'head') {
      const d = new THREE.Vector3(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize().multiplyScalar(HEAD_RADIUS * 0.55);
      const at: Vec3 = [b[0] + d.x, b[1] + d.y, b[2] + d.z];
      parts.push(
        <mesh key="head:ball" geometry={sphere} material={material} position={at} scale={HEAD_RADIUS} {...common} />,
      );
    }
  }

  return <group>{parts}</group>;
}

interface BoneProps {
  a: Vec3;
  b: Vec3;
  r: number;
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
  castShadow: boolean;
  renderOrder: number;
}

/** 반지름 1 · 길이 1 짜리 원기둥을 두 관절 사이로 늘린다 */
function Bone({ a, b, r, geometry, material, castShadow, renderOrder }: BoneProps) {
  const { position, quaternion, length } = useMemo(() => {
    const va = new THREE.Vector3(a[0], a[1], a[2]);
    const vb = new THREE.Vector3(b[0], b[1], b[2]);
    const dir = vb.clone().sub(va);
    const length = Math.max(dir.length(), 1e-4);
    const position = va.clone().add(vb).multiplyScalar(0.5);
    const quaternion = new THREE.Quaternion().setFromUnitVectors(UP, dir.normalize());
    return { position, quaternion, length };
  }, [a, b]);

  return (
    <mesh
      geometry={geometry}
      material={material}
      position={position}
      quaternion={quaternion}
      scale={[r, length, r]}
      castShadow={castShadow}
      renderOrder={renderOrder}
    />
  );
}
