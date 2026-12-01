import { useEffect, useMemo } from 'react';
import { Html, Line } from '@react-three/drei';
import * as THREE from 'three';
import type { Vec3 } from '@/types/analysis';
import { TARGET_HEX, wedgeJoints } from '@/utils/guidance';

interface AngleWedgesProps {
  /** 이 프레임의 내 관절 (뷰어에서 내 스켈레톤과 같은 group 안에 그린다) */
  student: Vec3[];
  /** 이 프레임의 코치 관절 (방향만 쓴다) */
  coach: Vec3[];
  jointNames: string[];
  /** 코치의 jointNames (좌우 반전이면 순서가 다르다) */
  coachJointNames: string[];
  /** 부채꼴을 그릴 뼈 (지금 보는 부위). 첫 번째에만 문구를 단다 */
  bones: string[];
  /** 첫 번째 부채꼴의 문구. 예: "더 깊이 앉으세요" */
  label?: string;
}

/** 이보다 작게 벌어진 프레임은 그리지 않는다 */
const MIN_DEG = 3;
const ARC_STEPS = 24;
const FILL_OPACITY = 0.42;
/** 뼈 · 몸에 가려지지 않게 깊이 검사 없이, 반투명한 몸(투명 목록) 다음에 그린다 */
const ON_TOP = { depthTest: false, depthWrite: false, transparent: true } as const;
const NO_ROTATION = new THREE.Quaternion();

/**
 * 내 뼈와 코치 뼈 사이의 각도를 부채꼴로: 중심 관절(utils/guidance wedgeJoints. 허벅지면 무릎)에서 내 뼈 방향부터
 * 코치 뼈 방향까지 연한 초록. 반지름은 내 뼈 길이라 호는 내 골반에서 "코치처럼 앉았을 때 내 골반" 까지 간다.
 * 초록 실선 = 코치 뼈 방향 (내 뼈를 여기까지 돌리면 같아진다). 받은 순간의 두 뼈로 그린다.
 * 위치가 아니라 방향만 비교하므로 (채점의 angleDiffDeg 와 같은 양) 코치를 어디에 세웠는지와 상관없다.
 * 언제 그릴지는 부르는 쪽이 정한다: 두 사람이 같은 체크포인트 자세에 있는 순간만 (utils/guidance guidanceFrame).
 */
export function AngleWedges({ student, coach, jointNames, coachJointNames, bones, label }: AngleWedgesProps) {
  return (
    <group>
      {bones.map((bone, i) => {
        const mine = wedgeJoints(jointNames, bone);
        const theirs = wedgeJoints(coachJointNames, bone);
        if (!mine || !theirs) return null;
        const [a, b] = [student[mine[0]], student[mine[1]]];
        const [ca, cb] = [coach[theirs[0]], coach[theirs[1]]];
        if (!a || !b || !ca || !cb) return null;
        return <Wedge key={bone} pivot={a} tip={b} coachFrom={ca} coachTo={cb} label={i === 0 ? label : undefined} />;
      })}
    </group>
  );
}

interface WedgeProps {
  pivot: Vec3;
  tip: Vec3;
  coachFrom: Vec3;
  coachTo: Vec3;
  label?: string;
}

function Wedge({ pivot, tip, coachFrom, coachTo, label }: WedgeProps) {
  const geo = useMemo(() => {
    const p = new THREE.Vector3(...pivot);
    const bone = new THREE.Vector3(...tip).sub(p);
    const length = bone.length();
    const u = bone.clone().normalize();
    const w = new THREE.Vector3(...coachTo).sub(new THREE.Vector3(...coachFrom)).normalize();
    if (!(length > 1e-4) || !(THREE.MathUtils.radToDeg(u.angleTo(w)) >= MIN_DEG)) return null;
    // 내 뼈 방향 → 코치 뼈 방향으로 조금씩 돌린 점들 (반지름 = 내 뼈 길이)
    const turn = new THREE.Quaternion().setFromUnitVectors(u, w);
    const step = new THREE.Quaternion();
    const arc = Array.from({ length: ARC_STEPS + 1 }, (_, i) =>
      u
        .clone()
        .applyQuaternion(step.slerpQuaternions(NO_ROTATION, turn, i / ARC_STEPS))
        .multiplyScalar(length)
        .add(p),
    );
    // 부채꼴 = 중심과 이웃한 호의 두 점으로 만든 삼각형들
    const positions = new Float32Array(ARC_STEPS * 9);
    for (let i = 0; i < ARC_STEPS; i++) {
      positions.set([p.x, p.y, p.z, arc[i].x, arc[i].y, arc[i].z, arc[i + 1].x, arc[i + 1].y, arc[i + 1].z], i * 9);
    }
    const fan = new THREE.BufferGeometry();
    fan.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    return { p, arc, target: arc[ARC_STEPS], fan };
  }, [pivot, tip, coachFrom, coachTo]);
  useEffect(() => () => geo?.fan.dispose(), [geo]);

  if (!geo) return null;
  return (
    <group>
      <mesh geometry={geo.fan} renderOrder={10}>
        <meshBasicMaterial color={TARGET_HEX} opacity={FILL_OPACITY} side={THREE.DoubleSide} {...ON_TOP} />
      </mesh>
      <Line points={geo.arc} color={TARGET_HEX} lineWidth={3} renderOrder={11} {...ON_TOP} />
      <Line points={[geo.p, geo.target]} color={TARGET_HEX} lineWidth={4} renderOrder={11} {...ON_TOP} />
      {label && (
        <Html position={geo.target} zIndexRange={[10, 0]} style={{ pointerEvents: 'none' }}>
          {/* 코치 방향 끝의 오른쪽에 (부채꼴을 가리지 않게) */}
          <span className="block translate-x-3 -translate-y-1/2 rounded-full bg-ink px-3 py-1.5 text-[13px] font-bold whitespace-nowrap text-white shadow">
            {label}
          </span>
        </Html>
      )}
    </group>
  );
}
