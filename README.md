# PINNs-and-FDM-FEM

2차원 파동방정식 $u_{tt}=c^2(u_{xx}+u_{yy})$ 을 **PINN(Physics-Informed Neural Network)** 과 **FDM(유한차분법)** 으로 풀고,
정확도·에너지 보존·오차 구조를 비교하는 프로젝트입니다.

- 영역: $\Omega=[0,1]^2$, $t\in[0,T]$
- 초기 조건: $u(x,y,0)=\sin\pi x\,\sin\pi y$, $u_t(x,y,0)=0$
- 경계 조건: $\partial\Omega$ 에서 $u=0$ (동차 디리클레)
- 정확해: $u=\sin\pi x\,\sin\pi y\,\cos(\sqrt2\,\pi c\,t)$

## 폴더 구조

```
notebooks/       실험 노트북 (아래 표)
src/pinn/        손실함수 초안 코드 (loss_v1.py, loss_v2.py)
docs/            보고서·정리 문서 (오차분석 보고서 .docx, 손실함수 설명, PINN vs FDM 비교)
docs/report_src  보고서 원본(Markdown)과 빌드 스크립트
docs/review      최종 검토 산출물 (검토 결과표, 추가 실험 계획, 참고문헌 확인, 연구 요약, 검토 계산)
docs/ic_layout   후속 연구: 초기조건 정보와 센서 배치가 PINN 역문제에 주는 영향 (단계별 보고서)
docs/archive     주차별 회의 메모, 이전 판 보고서
docs/figures     노트북 실행 결과 그림 (v4_adaptive: 보고서 5장 / v5_pulse: 6장 / v5_rbf: 6.4절 / pond_*: 7장)
```

## 노트북

| 노트북 | 내용 |
|---|---|
| `PINNS_구현_뼈대.ipynb` | 최초 구현 뼈대 (점 → 신경망 → 손실 → 최적화) |
| `손실함수_구현_가중치 적용 X.ipynb` | 가중치 없는 손실함수 구현 |
| `PINNS_v2.ipynb` | 상대 L2 오차, 재샘플링/Sobol, 가중치(고정·grad-norm), Adam → L-BFGS |
| `PINNS_v2_time_marching.ipynb` | v2 + **PDE 내부 영역 Time-Marching** (`TM_MODE`): 시간 구간 분할 / 인과성 가중치(Causal PINN) / 시간축 적응형 샘플링 |
| `PINNS_v3.ipynb` | Time-Marching + 입력 정규화, hard BC, 초기 기울기 손실, 안정적인 grad-norm, L-BFGS 발산 복원, **에너지·잔차 오차 추정 검증**(보고서 4장, 5.2절), **FDM 기준선·수렴 차수·PINN vs FDM 오차 맵**(보고서 5.4절) |
| `PINNS_v4_adaptive.ipynb` | v3 + **중요도 기반 샘플링**(`AS_*`): 인과성 가중치가 0에 가까운 시간대의 PDE 점 생략(`AS_SKIP`), 인과성 가중치 × 잔차 크기에 따른 적응 샘플링(`AS_MODE="rad"`), 계산량 지표(누적 PDE 점 계산 수), 실행 간 비교 셀. 기본 설정은 `T = 3`, 강한 인과성(`eps = [1, 10, 100]`). 보고서 5장 |
| `PINNS_v5_pulse.ipynb` | 좁은 초기 펄스(가우시안 돌 3개) 문제에서 PDE 점 샘플링 비교: `uniform` / `rad` / `skip+rad` × 여러 $N_f$. 정확해 대신 고해상도 FDM(401×401) 기준해, Fourier feature 입력, 비교 실험 셀(오차 vs 점 수). 보고서 6장 |
| `PINNS_v5_ver2_rbf.ipynb` | v5 와 같은 좁은 펄스 문제에서 **입력층 비교**: 가우시안 RBF 층(중심·폭 학습) → tanh MLP / RBF → 선형 출력 / Fourier feature(v5). 샘플링은 기본이 균등이며, 비교 실험 셀(오차 vs $N_f$, 오차 vs 학습 시간)은 RBF 입력층에서 `uniform` / `rad` / `skip+rad`를 비교하도록 설정되어 있음(이 비교의 실행 결과는 아직 없음). 학습된 RBF 중심 그림. 1차 실행: 상대 오차 0.154(Fourier) → 0.072(RBF). 보고서 6.4절 |
| `PINNS_inverse_pond.ipynb` | **역문제**: 돌 3개를 떨어뜨린 연못에서 부표 센서 기록만으로 파속 $c$ 와 전체 파동 복원. 돌 위치를 아는 경우(A)·모르는 경우(B)를 PINN과 FDM(c 탐색, 돌 위치를 추측한 FDM)으로 비교. **7번: 센서 수(4 ~ 36개)와 잡음(0 ~ 10%)을 바꾼 비교 실험**. 보고서 7장 |
| `PINNS_inverse_ic_layout.ipynb` | **역문제 후속 연구 (단계별)**: 초기 속도 정보(Model A: $v_0=0$을 앎, Model B: 모름. 둘 다 돌 위치는 모름)와 센서 개수·배치가 $c$ 식별에 주는 영향. 지시서의 Cell 1 ~ 14 구성, `STAGE`로 단계 선택, 결과는 실행마다 `results.csv`에 저장하고 이어 하기 가능. 2단계(최소 검증) Colab 실행 완료: 기존 결과 재현, 짧은 학습에서는 $c$가 수렴하지 않아 3단계부터 전체 학습으로 정함. 3단계(seed 5개 A/B 비교, 30회) Colab 실행 완료: 센서 16개 격자에서 $c$ 오차 Model A 0.39%, Model B 3.09% (seed 5개 모두 A가 작음, 배치 하나의 결과). 4단계(센서 개수 실험)는 학습 길이를 S2(Adam 15,000회, 학습률 1e-3 → 1e-4)로 정했고, 첫 묶음 24회(개수 6 × A/B를 S2와 Adam 30,000회로)를 먼저 돌렸다. 첫 묶음 Colab 실행 완료(5.62시간): 실행 전에 정한 기준(|c_S2 − c_30k| ≤ 0.0058)을 Model B의 센서 4, 8개가 넘었다(0.0119, 0.0161). 12개 이상과 Model A는 기준 안. 센서 4개는 두 학습 길이 모두 $c$ 오차 46~50%. 사용자 결정 (나): 본 실험은 S2로 두고, 먼저 센서 4·8개 × 배치 9개 × A/B를 Adam 30,000회로 돌려(36회, `conv_s0`, T4 약 11.1시간) 학습 길이를 다시 확인한다. 지금 노트북은 `conv_s0`까지 돌리고 멈춘다(Colab 실행 전). `docs/ic_layout` |
| `PINNS_inverse_ic_layout_prep.ipynb` | 위 후속 연구의 **4단계 준비 시험** (Colab T4 실행 완료, 약 71분): (1) 속도 시험: 프로세스 2개 동시 실행의 시간과 결과 일치, 프로세스 1·2·3개의 한 걸음 시간, 모델 1·2·5·10개 묶음 학습의 한 걸음 시간. (2) 학습 길이 점검: Model B seed 0·1, Model A seed 0을 Adam 30,000회로 돌려 B의 $c$가 15,000회 뒤에도 0.8 쪽으로 움직이는지. 결과는 본 실험과 다른 Drive 폴더(`pinn_ic_layout_prep`)에 저장한다. 결과: 동시 실행과 묶음 학습으로는 1.03~1.14배밖에 빨라지지 않아 지금 방식을 유지한다. Adam 30,000회에서 B의 $c$가 15,000회보다 0.010~0.012 더 줄어(3단계 seed 간 표준편차의 3.5~4배) 4단계 학습 길이를 다시 정해야 한다. `docs/ic_layout` |

모든 하이퍼파라미터는 각 노트북의 **0번 설정 셀**에서만 바꿉니다.

## 실행

Colab: 각 노트북 맨 위의 *Open in Colab* 배지를 누르면 됩니다.

로컬:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/PINNS_v3.ipynb
```
