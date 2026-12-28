# 부록 A. 기호와 코드 변수의 대응

코드와 결과 파일의 이름은 바꾸지 않았다. 표 A.1로 이 보고서의 기호와 연결한다. 그림 3.1과 그림 6.4는 노트북이 만든 그림이므로 코드의 이름과 영어 표기가 남아 있다.

| 이 보고서의 기호 | 새 노트북의 변수 | 결과 CSV의 열 | 주의할 점 |
|---|---|---|---|
| $\hat{c}$ | `cpar()`, `WaveSpeed.value()` | `c_raw`, `c_adam_end` | 부호를 포함한 값. 노트북이 그린 그림의 축에는 `c_raw` 또는 `c`로 적혀 있다 |
| $c_{*}$ | `C_TRUE` | | |
| $\zeta$ | `WaveSpeed.theta` | `c_theta` | 이름이 theta이지만 신경망 파라미터 $\theta$가 아니다 |
| $\theta$ | `model.net`의 가중치와 편향 | | |
| $B_{F}$ | `PINN.B` | | Model B와 관계없다 |
| $u_{\theta}$ | `model(x, y, t)` | | hard BC를 곱한 값 |
| $w$ | `SIGMA` | | 잡음의 표준편차가 아니다 |
| $(\xi_{i},\eta_{i},d_{i})$, $u_{0}$ | `STONES`, `u0_stones` | | |
| $\sigma$ | `NOISE * AMP` | `noise` | `AMP`(초기 변위의 최댓값)는 1.0000이다 |
| $z_{jl}$ | `d_obs`, `obs["u_d"]` | | |
| $(x_{j},y_{j})$ | `sx`, `sy` (정수 번호 `ix`, `iy`) | `layout_key`, `layout_hash` | 좌표는 정수 번호를 100으로 나눈 값 |
| $N_{s}$, $N_{t}$ | `sensor_count`, `N_T_OBS` | `sensor_count` | |
| $r_{\theta}$ | `pde_residual` | | |
| $L_{p}$ | `L_pde` | `PDE_loss`, `train_pde_last` | 앞의 열은 평가용 점, 뒤의 열은 학습 점에서 잰 값. 가중치를 곱하지 않았다 |
| $L_{d}$ | `L_data` | `observation_loss`, `train_data_last` | |
| $L_{v}$ | `L_v0` | `velocity_loss` | Model B에서는 학습에 쓰지 않고 재기만 한 값 |
| 초기 변위 손실 | `L_u0` | `IC_loss` | 기존 경우 A의 재현에만 학습에 쓰였다 |
| 경계 오차 | | `BC_loss` | hard BC이므로 항상 0 |
| $\mu_{p}$, $\mu_{d}$, $\mu_{v}$ | `W_PDE`, `W_DATA`, `W_ICV * SIGMA**2` | | |
| $N_{f}$, $N_{ic}$ | `n_f`, `N_IC` | `n_f` | |
| $E_{c}$ | | `E_c` | 단위는 %. 코드의 식에는 $\lvert\hat{c}\rvert$가 들어가지만 모든 실행에서 $\hat{c}>0$이므로 값은 같다 |
| $E_{u}$ | | `relative_L2_error` | 단위는 비율 |
| $E_{u_{0}}$ | | `initial_displacement_error` | 단위는 비율 |
| $E_{v}$ | | `initial_velocity_error` | 단위는 비율 |
| $L_{d}/\sigma^{2}$ | | `data_misfit_ratio` | |
| $c$의 끝 변화폭 | | `c_drift_last10` | |
| $\Vert J_{c}\Vert$, $\sqrt{I_{0}}$ | `info_sens_c`, `S_c` | `info_sens_c`, `S_c` | $c$를 ±0.01 바꾼 FDM 해의 중심차분으로 계산 |
| $h_{X}$ | `fill_dist` | `fill_dist` | $[0,1]^{2}$의 201 × 201점에서 계산 |
| 최근접 거리 평균, 센서 간 평균 거리, 위치 분산, 보로노이 변동계수 | `nn_mean`, `pair_mean`, `pos_var`, `voronoi_cv` | 같은 이름 | |
| Model A, Model B | `MODELS["A"]`, `MODELS["B"]` | `model`, `initial_velocity_known` | 기존 노트북의 경우 A는 `A_u0`이다 |

: 표 A.1 기호, 코드 변수, CSV 열의 대응

# 부록 B. 수치의 출처

본문에 나오는 주요 수치가 어느 파일에서 왔는지 표 B.1에 적었다.

| 본문의 위치 | 출처 |
|---|---|
| 표 1.1, 표 3.3, 표 6.5, 6.4절 (1) \~ (4) | `notebooks/PINNS_inverse_pond.ipynb`의 저장된 출력과 설명. 날짜는 이 파일의 git 기록(`1bdc043`, `ead8333`, `6bb33d7`), CPU 실행의 값은 커밋 `f05209a`의 출력 |
| 2.3절의 참 해 오차와 격자 점검 | 지난 보고서 부록 C.3, 표 7.2 |
| 3.6절의 학습 전 파속 0.3 \~ 0.5 | 새 노트북 Cell 1 \~ 7의 코드로 만든 초기 신경망. `report/checks/check_initial_c.py` |
| 3.6절의 손실과 첫 걸음의 파속 | 2단계 노트북(커밋 `3291be2`)의 출력 |
| 표 3.6, 그림 3.1 | 새 노트북 Cell 3의 배치 생성 코드. 그림은 `docs/ic_layout/figures/stage2/graph09_sensor_layouts.png` |
| 표 4.1, 표 4.3, $\Lambda$ | `docs/ic_layout/results/math/stage4_layout_math.csv`의 격자 배치 행(`grid16`, `grid36`)과 `checks/layout_math_indicators_out.txt` |
| 표 4.2 | `docs/ic_layout/checks/single_mode_example_out.txt` |
| 표 6.1, 6.1절의 계산량 | `docs/ic_layout/1단계_기존코드분석.md`의 3장, 5장, 8장 |
| 표 6.2, 표 6.6, 그림 6.1, 6.2절 | `docs/ic_layout/results/stage2_runs_8d941f680f.csv`, 2단계 노트북(커밋 `3291be2`)의 출력 |
| 표 6.3, 표 6.4, 그림 6.2 \~ 6.4, 6.3절 | `docs/ic_layout/results/stage3_runs_8d941f680f.csv`, `checks/stage3_summary_out.txt`, 3단계 노트북(커밋 `1b5a06a`)의 출력과 그림(`docs/ic_layout/figures/stage3/`) |
| 표 6.7, 6.4절 (10)과 (11) | `docs/ic_layout/results/prep/`의 CSV, `docs/ic_layout/4단계_준비시험.md`, `4단계_첫묶음.md`, `4단계_conv_s0.md` |
| 표 6.8, 표 6.9, 그림 6.5, 그림 6.6, 6.5절 | `docs/ic_layout/results/stage4/stage4_runs_1daae0a005.csv` |
| 표 6.10 | `docs/ic_layout/results/math/stage4_layout_math.csv`의 무작위 배치 행. 방향의 수 35와 44는 `report/checks/check_formulas.py` |
| 표 6.11의 모드 모형 | `docs/ic_layout/checks/reference_wave_speed_out.txt`. 식 (6.1)의 계산은 `report/checks/check_initial_c.py` |
| 표 6.12 | `docs/ic_layout/4단계_배치수학지표.md` 8장(예측), `4단계_종합.md`(판정 방법과 판정), `checks/stage4_predictions_out.txt` |

: 표 B.1 주요 수치의 출처. 본문의 수치는 `report/checks/check_numbers.py`로, 4장의 식은 `report/checks/check_formulas.py`로 다시 확인했다. 점검 스크립트는 모두 PINN을 학습하지 않는다.
