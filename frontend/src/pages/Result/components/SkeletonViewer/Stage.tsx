import { useEffect, useMemo } from 'react';
import { Grid } from '@react-three/drei';
import * as THREE from 'three';
import type { Vec3 } from '@/types/analysis';
import { screenRight } from '@/utils/skeleton';
import { STAGE_COLORS } from './stageColors';

const { top: TOP, horizon: HORIZON, floor: FLOOR } = STAGE_COLORS;

/** 그림자 진하기 (0 ~ 1) */
const SHADOW_OPACITY = 0.2;

interface StageProps {
  /** 몸 → 카메라 단위벡터 (첫 시점). 조명이 그쪽 왼쪽 위에서 비춰서 그림자가 사람의 오른쪽 뒤로 떨어진다 */
  viewDirection: Vec3;
  /** 두 시퀀스의 크기 (가장 긴 축, m). 그림자 범위 · 바닥이 흐려지는 거리 */
  size: number;
  /** 바닥 높이 */
  floorY: number;
}

/**
 * 3D 뷰어의 무대: 위로 갈수록 어두워지는 벽, 멀어질수록 벽과 이어지는 바닥, 옅은 격자, 그림자를 떨어뜨리는 조명.
 * 벽 · 바닥은 조명을 안 받는 색이라 화면 색이 위 상수 그대로 나온다. 그림자는 바닥 위의 ShadowMaterial 한 장.
 */
export function Stage({ viewDirection, size, floorY }: StageProps) {
  const backdrop = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: { top: { value: new THREE.Color(TOP) }, horizon: { value: new THREE.Color(HORIZON) } },
        vertexShader: /* glsl */ `
          varying vec3 vDir;
          void main() {
            vDir = normalize(position);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }`,
        fragmentShader: /* glsl */ `
          uniform vec3 top;
          uniform vec3 horizon;
          varying vec3 vDir;
          void main() {
            vec3 c = mix(horizon, top, smoothstep(0.0, 0.55, vDir.y));
            gl_FragColor = vec4(c, 1.0);
            #include <colorspace_fragment>
            // 옅은 회색 그라디언트의 줄무늬(banding) 방지
            gl_FragColor.rgb += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
          }`,
        side: THREE.BackSide,
        depthWrite: false,
      }),
    [],
  );
  const floor = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: {
          near: { value: new THREE.Color(FLOOR) },
          horizon: { value: new THREE.Color(HORIZON) },
          fade: { value: new THREE.Vector2(size * 1.2, size * 9) },
        },
        vertexShader: /* glsl */ `
          varying vec2 vXZ;
          void main() {
            vec4 world = modelMatrix * vec4(position, 1.0);
            vXZ = world.xz;
            gl_Position = projectionMatrix * viewMatrix * world;
          }`,
        fragmentShader: /* glsl */ `
          uniform vec3 near;
          uniform vec3 horizon;
          uniform vec2 fade;
          varying vec2 vXZ;
          void main() {
            vec3 c = mix(near, horizon, smoothstep(fade.x, fade.y, length(vXZ)));
            gl_FragColor = vec4(c, 1.0);
            #include <colorspace_fragment>
            gl_FragColor.rgb += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
          }`,
      }),
    [size],
  );
  useEffect(
    () => () => {
      backdrop.dispose();
      floor.dispose();
    },
    [backdrop, floor],
  );

  // 조명: 카메라 쪽에서 봤을 때 왼쪽 앞 위
  const keyLight = useMemo<Vec3>(() => {
    const [dx, , dz] = viewDirection;
    const len = Math.hypot(dx, dz) || 1;
    const right = screenRight(viewDirection);
    const v: Vec3 = [(dx / len) * 0.8 - right[0] * 0.9, 1.6, (dz / len) * 0.8 - right[2] * 0.9];
    const n = Math.hypot(...v);
    return [(v[0] / n) * 6, (v[1] / n) * 6, (v[2] / n) * 6];
  }, [viewDirection]);
  const reach = size * 1.4;

  return (
    <>
      {/* 세기는 톤 매핑 없는(flat) 기준: 빛 받는 면 ≈ 재질 색 그대로, 그늘 면 ≈ 55% (three 의 확산광 = 세기 / π) */}
      <hemisphereLight args={['#ffffff', '#c9ced4', 1.6]} />
      <directionalLight
        position={keyLight}
        intensity={1.9}
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-bias={-0.0004}
        shadow-normalBias={0.02}
        shadow-camera-left={-reach}
        shadow-camera-right={reach}
        shadow-camera-top={reach}
        shadow-camera-bottom={-reach}
        shadow-camera-near={0.5}
        shadow-camera-far={14}
      />
      {/* 반대편에서 약하게: 그림자 쪽 면이 뭉개지지 않게 */}
      <directionalLight position={[-keyLight[0], keyLight[1] * 0.5, -keyLight[2]]} intensity={0.5} />

      <mesh material={backdrop} renderOrder={-2} frustumCulled={false}>
        <sphereGeometry args={[60, 48, 24]} />
      </mesh>
      <mesh material={floor} rotation-x={-Math.PI / 2} position-y={floorY} renderOrder={-1}>
        <circleGeometry args={[55, 96]} />
      </mesh>
      <Grid
        position={[0, floorY + 0.001, 0]}
        args={[1, 1]}
        infiniteGrid
        cellSize={0.25}
        cellThickness={0.5}
        cellColor="#c6ccd2"
        sectionSize={1}
        sectionThickness={0.9}
        sectionColor="#b6bdc5"
        fadeDistance={size * 3.2}
        fadeStrength={2}
        fadeFrom={0}
      />
      <mesh rotation-x={-Math.PI / 2} position-y={floorY + 0.002} receiveShadow renderOrder={1}>
        <planeGeometry args={[reach * 4, reach * 4]} />
        <shadowMaterial transparent opacity={SHADOW_OPACITY} depthWrite={false} />
      </mesh>
    </>
  );
}
