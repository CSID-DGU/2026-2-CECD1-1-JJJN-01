# experiment — CP-DTW 3종목 실험

스쿼트 · 데드리프트 · 벤치프레스에서 CP-DTW(`engine/pipeline/motion_scoring`)를 선행 기술 방식(① 프레임 전체 DTW)과 비교하고, CP-DTW 를 구성 요소로 나눠 잰다 (② DTW 짝짓기 · ③ 방문 순번 뺌 · ④ CP-DTW, `logs/FINAL.md`).
DTW 부분만 본다 (영상 → 관절 추정, 리타게팅은 넣지 않는다). 엔진 코드는 고치지 않고 그대로 불러 쓴다.

- 계획: [two_track_plan.md](two_track_plan.md) (실험 1 상세: [plan.html](plan.html)) · 결과: [report/report.html](report/report.html) · 보완 계획: [feedback.md](feedback.md)

## 설계 — 투 트랙

계획은 [two_track_plan.md](two_track_plan.md). 두 실험을 엔진 수정 전(`results/before/`)과 후(`results/after/`)에 한 번씩 돌렸다.

| | 실험 1 — 정렬 | 실험 2 — 자세 판정 |
| --- | --- | --- |
| 질문 | 반복 구조가 다를 때 누가 맞게 짝짓는가 | 자세가 다른 곳을 얼마나 작은 크기부터, 어느 부위로, 몇 도로 찾는가 |
| 조건 | 횟수(5 / 3 / 7회) × 차이(없음 / 느린 반복 / 얕은 반복) = 9개 | 5회 고정. 2 · 4번째 반복에 가동 범위 90–60% 또는 주동 부위 오류 10–30°, 잡음 없음 / σ 0.5 cm = 16개 |
| 방법 | M (CP-DTW, 서비스 설정) 대 D1 (DTW 짝짓기: CP-DTW 판정 + 프레임 DTW 경로로 체크포인트 짝짓기) · A (Drop-DTW만) · O (정답 경로) | M 하나 |
| 쌍 수 | 3종목 × 9 × 시드 30 = 810 | 3종목 × 16 × 시드 30 = 1,440 |

시드는 dev 10개(고르는 데 쓴다) · test 20개(보고한다).

## 실행 (Windows)

```
cd experiment
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python check_setup.py                         # 생성기 검증 (FK, 반복 이음, 자기 자신과 비교, 정답 경로)
.venv\Scripts\python run.py --track 1 --tag after --jobs 10   # 810쌍, 약 4분 → results/after/track1.jsonl
.venv\Scripts\python run.py --track 2 --tag after --jobs 10   # 1,440쌍, 약 2분 → results/after/track2.jsonl
.venv\Scripts\python report.py                              # results/before + after → report/report.html, results/summary.csv
```

`run.py --exercise squat --cond E0 C3 --seeds 3 --out x.jsonl` 처럼 일부만 돌릴 수 있다. `--save-samples` 를 주면 생성한 클립을 `data/` 에 남긴다.
`results/before/` 는 2026-12-13 수정 전 엔진으로 만든 것이라 지금 코드로는 다시 만들 수 없다. `results/dev_sweep/` 는 τ 설정값을 고를 때 쓴 dev 실행이다
(환경 변수 `EXP_CFG='{"tau_pct": 90}'` 로 엔진 설정을 덮어써서 돌린다).

원본(`data/source/*.npz`)은 FBX 에서 한 번 뽑아 둔 것이다. 다시 뽑을 때:

```
blender -b --factory-startup -P extract/dump_fbx.py -- "Air Squat.fbx" data/source/air_squat_src.npz
blender -b --factory-startup -P extract/dump_fbx.py -- "Deadlift.fbx" data/source/deadlift_src.npz --keep-scale
blender -b --factory-startup -P extract/dump_fbx.py -- "Bench Press.fbx" data/source/bench_press_src.npz --keep-scale
```

벤치프레스 · 데드리프트는 `--keep-scale` 로 뽑는다 (이미 1.75 m. 벤치프레스 1프레임은 누운 자세라 메시 높이로 키를 맞추면 안 된다).

## 폴더

| 경로 | 내용 |
| --- | --- |
| `exercises.py` | 종목 프로필: 원본 파일, 위상 프레임(D · B · U · S), 주동 뼈 |
| `conditions.py` | 두 실험의 조건 (9개 + 16개), 시드 |
| `gen/` | 생성기: 타임라인 → 자세(numpy FK) → 정답 |
| `methods/` | M (`cpdtw.py`), D1 · A · O (`variants.py`) |
| `eval/` | 채점(`metrics.py`), 집계(`summary.py`), 통계, 그림 |
| `run.py`, `report.py`, `check_setup.py` | 실행 · 보고서 · 생성기 검증 |
| `archive/` | 11월 스쿼트 단독 실험의 산출물과 당시 코드 (git 에 올리지 않는다) |

## 지표를 읽을 때

반복이 서로 같으므로 "어느 반복이 빠졌는가"는 자세만으로 정해지지 않는다. `rep_acc`, `struct_f1`, `acc100`, `false_*` 는
"앞에서부터 순서대로 짝짓고 남는 끝이 누락 · 추가"라는 약속으로 채점한다. `verdict_ok`, `count_correct`, `acc100_phase` 는 그 약속과 무관하다.
둘을 같이 봐야 한다 (report.html 표 1).
