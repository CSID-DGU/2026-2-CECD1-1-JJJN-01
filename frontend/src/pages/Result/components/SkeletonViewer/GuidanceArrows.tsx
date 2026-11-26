import { useMemo, useRef } from 'react';
import { Html, Line } from '@react-three/drei';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { Vec3 } from '@/types/analysis';
import { boneJoints, type GuideArrow, SEVERITY_HEX, severity, TARGET_HEX } from '@/utils/guidance';

interface GuidanceArrowsProps {
  /** 이 프레임의 내 관절 (뷰어에서 내 스켈레톤과 같은 group 안에 그린다) */
  student: Vec3[];
  /** 이 프레임의 코치 관절, 내 발 위에 세운 것 (utils/guidance feetOffset) */
  coach: Vec3[];
  jointNames: string[];
  /** 코치의 jointNames (좌우 반전이면 순서가 다르다) */
  coachJointNames: string[];
  /** utils/guidance guideArrows. 첫 번째에만 문구를 단다 */
  arrows: GuideArrow[];
  /** 첫 번째 화살표의 문구. 예: "더 깊이 앉으세요" */
  label?: string;
}

/** 이보다 작게 어긋난 프레임은 그리지 않는다 */
const MIN_DEG = 3;
const MIN_MOVE_M = 0.02;
const ARC_STEPS = 24;
/** 화살표는 뼈에 가려지지 않게 깊이 검사 없이 맨 나중에 그린다 */
const ON_TOP = { depthTest: false, renderOrder: 10 } as const;

/**
 * 고칠 방향 가이던스 (utils/guidance GuideArrow).
 *  move   내 관절(예: 골반) → 내 발 위에 세운 코치의 같은 관절. 초록 점 = 목표 위치, 문구에 거리(cm)
 *  rotate 내 뼈 끝 → 코치 뼈 방향으로 돌린 끝 (관절 중심의 호). 초록 점선 = 목표 뼈
 * 화살표 위를 점이 반복해서 지나가며 움직일 방향을 보여준다.
 */
export function GuidanceArrows({ student, coach, jointNames, coachJointNames, arrows, label }: GuidanceArrowsProps) {
  return (
    <group>
      {arrows.map((arrow, i) => {
        const color = SEVERITY_HEX[severity(arrow.deviation.angleDiffDeg)];
        const text = i === 0 ? label : undefined;
        if (arrow.kind === 'move') {
          const from = student[jointNames.indexOf(arrow.joint)];
          let to = coach[coachJointNames.indexOf(arrow.joint)];
          if (!from || !to) return null;
          if (arrow.depth) {
            // 앉은 깊이: 높이만. 문구와 반대쪽(예: "더 깊이" 인데 이미 더 낮다)이면 그리지 않는다
            if (to[1] < from[1] !== (arrow.deviation.direction === 'down')) return null;
            to = [from[0], to[1], from[2]];
          }
          return <MoveArrow key={arrow.joint} from={from} to={to} color={color} label={text} />;
        }
        const joints = boneJoints(jointNames, arrow.deviation.bone);
        const coachJoints = boneJoints(coachJointNames, arrow.deviation.bone);
        if (!joints || !coachJoints || !student[joints[1]] || !coach[coachJoints[1]]) return null;
        return (
          <RotateArrow
            key={arrow.deviation.bone}
            pivot={student[joints[0]]}
            tip={student[joints[1]]}
            coachFrom={coach[coachJoints[0]]}
            coachTo={coach[coachJoints[1]]}
            color={color}
            label={text}
          />
        );
      })}
    </group>
  );
}

/** 길(점들)을 따라 반복해서 움직이는 점 */
function useTravellingDot(path: THREE.Vector3[] | null) {
  const dot = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    if (!path || path.length < 2 || !dot.current) return;
    const f = ((clock.getElapsedTime() * 0.7) % 1) * (path.length - 1);
    const i = Math.min(Math.floor(f), path.length - 2);
    dot.current.position.lerpVectors(path[i], path[i + 1], f - i);
  });
  return dot;
}

function Label({ at, color, children }: { at: THREE.Vector3; color: string; children: string }) {
  return (
    <Html position={at} zIndexRange={[10, 0]} style={{ pointerEvents: 'none' }}>
      {/* 목표 점의 오른쪽에 (화살표와 점을 가리지 않게) */}
      <span
        className="block translate-x-3 -translate-y-1/2 rounded-full px-3 py-1.5 text-[13px] font-bold whitespace-nowrap text-white shadow"
        style={{ background: color }}
      >
        {children}
      </span>
    </Html>
  );
}

interface MoveArrowProps {
  from: Vec3;
  to: Vec3;
  color: string;
  label?: string;
}

function MoveArrow({ from, to, color, label }: MoveArrowProps) {
  const geo = useMemo(() => {
    const a = new THREE.Vector3(...from);
    const b = new THREE.Vector3(...to);
    const length = a.distanceTo(b);
    if (!(length >= MIN_MOVE_M)) return null;
    const dir = b.clone().sub(a).normalize();
    const size = 0.05;
    return {
      a,
      b,
      cm: Math.round(length * 100),
      path: [a, b],
      // 화살촉은 목표 점 바로 앞에서 끝난다
      head: b.clone().sub(dir.clone().multiplyScalar(size * 0.9)),
      headTurn: new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir),
      lineEnd: b.clone().sub(dir.clone().multiplyScalar(size * 1.2)),
      size,
    };
  }, [from, to]);
  const dot = useTravellingDot(geo ? geo.path : null);

  if (!geo) return null;
  return (
    <group>
      <Line points={[geo.a, geo.lineEnd]} color={color} lineWidth={6} {...ON_TOP} />
      <mesh renderOrder={ON_TOP.renderOrder} position={geo.head} quaternion={geo.headTurn}>
        <coneGeometry args={[geo.size * 0.5, geo.size * 0.9, 16]} />
        <meshStandardMaterial color={color} depthTest={false} />
      </mesh>
      <mesh renderOrder={ON_TOP.renderOrder} position={geo.b}>
        <sphereGeometry args={[geo.size * 0.55, 20, 20]} />
        <meshStandardMaterial color={TARGET_HEX} depthTest={false} />
      </mesh>
      <mesh renderOrder={ON_TOP.renderOrder} ref={dot}>
        <sphereGeometry args={[geo.size * 0.3, 12, 12]} />
        <meshBasicMaterial color={color} depthTest={false} />
      </mesh>
      {label && <Label at={geo.b} color={color}>{`${label} · ${geo.cm}cm`}</Label>}
    </group>
  );
}

interface RotateArrowProps {
  pivot: Vec3;
  tip: Vec3;
  coachFrom: Vec3;
  coachTo: Vec3;
  color: string;
  label?: string;
}

function RotateArrow({ pivot, tip, coachFrom, coachTo, color, label }: RotateArrowProps) {
  const geo = useMemo(() => {
    const p = new THREE.Vector3(...pivot);
    const bone = new THREE.Vector3(...tip).sub(p);
    const length = bone.length();
    const u = bone.clone().normalize();
    const w = new THREE.Vector3(...coachTo).sub(new THREE.Vector3(...coachFrom)).normalize();
    const deg = THREE.MathUtils.radToDeg(u.angleTo(w));
    if (!(length > 1e-4) || !(deg >= MIN_DEG)) return null;
    const turn = new THREE.Quaternion().setFromUnitVectors(u, w);
    const arc = Array.from({ length: ARC_STEPS + 1 }, (_, i) =>
      u
        .clone()
        .applyQuaternion(new THREE.Quaternion().slerpQuaternions(new THREE.Quaternion(), turn, i / ARC_STEPS))
        .multiplyScalar(length)
        .add(p),
    );
    const target = arc[ARC_STEPS];
    const tangent = target
      .clone()
      .sub(arc[ARC_STEPS - 1])
      .normalize();
    const head = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent);
    return { p, arc, target, head, size: Math.max(length * 0.12, 0.03) };
  }, [pivot, tip, coachFrom, coachTo]);
  const dot = useTravellingDot(geo ? geo.arc : null);

  if (!geo) return null;
  return (
    <group>
      <Line
        points={[geo.p, geo.target]}
        color={TARGET_HEX}
        lineWidth={4}
        dashed
        dashSize={0.03}
        gapSize={0.02}
        {...ON_TOP}
      />
      <mesh renderOrder={ON_TOP.renderOrder} position={geo.target}>
        <sphereGeometry args={[geo.size * 0.45, 16, 16]} />
        <meshStandardMaterial color={TARGET_HEX} depthTest={false} />
      </mesh>
      <Line points={geo.arc} color={color} lineWidth={6} {...ON_TOP} />
      <mesh renderOrder={ON_TOP.renderOrder} position={geo.target} quaternion={geo.head}>
        <coneGeometry args={[geo.size * 0.45, geo.size, 16]} />
        <meshStandardMaterial color={color} depthTest={false} />
      </mesh>
      <mesh renderOrder={ON_TOP.renderOrder} ref={dot}>
        <sphereGeometry args={[geo.size * 0.3, 12, 12]} />
        <meshBasicMaterial color={color} depthTest={false} />
      </mesh>
      {label && (
        <Label at={geo.target} color={color}>
          {label}
        </Label>
      )}
    </group>
  );
}
