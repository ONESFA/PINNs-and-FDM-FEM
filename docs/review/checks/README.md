# 검토 중 수행한 확인 계산

최종 검토 과정에서 CPU로 새로 실행한 계산이다. 노트북의 기존 실험(GPU 학습)을 다시 돌린 것이 아니다. 기존 수치를 재현하거나 그 해석을 점검하는 용도이며, 보고서의 부록 C에 대응한다. 보고서에서는 이 계산의 결과를 [검토 계산]으로 표시하였다.

| 파일 | 보고서 위치 | 내용 | 실행 시간 | 출력 |
|---|---|---|---|---|
| `fdm_closed_form.py` | 5.4절, 부록 C.1 | P1(단일 고유모드)에서 leapfrog FDM 오차의 닫힌 꼴. 노트북 표의 값을 유효숫자 4자리까지 재현한다. | 1초 미만 | `fdm_closed_form_out.txt` |
| `conv.py` | 6.1절(표 6.1), 부록 C.2 | P2(좁은 펄스) FDM 기준해의 격자 수렴. $n_x$ = 101, 201, 401, 801, 1601. | 약 2분 | `conv_pulse_out.txt`, `conv_pulse.json` |
| `pond.py` | 7.3절(표 7.2), 부록 C.3 | P3(연못) 정답 자료의 격자 정확도, 그리고 정답 격자를 바꿨을 때 FDM-A의 $c$ 추정(inverse crime 점검). | 약 1분 | `pond_out.txt` |
| `profile_seeds.py` | 8.3절 과제 2, 부록 C.4 | P3의 식별 가능성 예비 계산. 사인 모드 모형에서 초기조건 계수를 능형 최소제곱으로 소거한 $c$의 프로파일. 잡음 없는 자료 1개와 잡음 seed 10개. | 약 6분 | `profile_seeds_out.txt`, `profile_seeds.json` |

실행 시간은 검토에 쓴 컨테이너(CPU 4개)에서 잰 값이다. Colab 실행 시간과 비교할 수 없다.

## 실행 방법

Python 3과 numpy만 있으면 된다(검토 환경: Python 3.13, numpy 2.5). 각 스크립트는 이 폴더에서 실행한다.

```bash
cd docs/review/checks
```

```bash
python3 fdm_closed_form.py
```

```bash
python3 conv.py
```

```bash
python3 pond.py
```

```bash
python3 profile_seeds.py
```

`profile_seeds.py`는 `pond.py`의 FDM 함수를 가져다 쓰므로 두 파일이 같은 폴더에 있어야 한다.

## 노트북과의 관계

- `conv.py`는 `notebooks/PINNS_v5_pulse.ipynb`의 FDM과 같은 스킴(leapfrog)과 첫 단계, 같은 초기조건($\sigma=0.05$인 가우시안 3개), $\lambda=0.5$, 저장 시각 61개를 쓴다. 다른 점은 미세 격자의 메모리를 줄이려고 결과를 $101\times101$ 공통 점에만 저장한다는 것뿐이다. 시간 전진 자체는 전체 격자에서 한다.
- `pond.py`는 `notebooks/PINNS_inverse_pond.ipynb`의 정문제 FDM(관측 시각 101개에 맞춘 시간 단계), 돌 3개의 초기 수면($\sigma=0.06$), 센서 배치(0.1 \~ 0.9의 격자), FDM-A의 탐색(0.3 \~ 2.0을 12점으로 훑은 뒤 황금분할, 허용오차 $10^{-3}$)을 옮겨 왔다. 잡음은 넣지 않았다.
- `fdm_closed_form.py`는 `notebooks/PINNS_v4_adaptive.ipynb`의 FDM 비교와 같은 설정($c=1$, $T=3$, $\lambda=0.5$)이다. 격자 해를 직접 계산하지 않고, 이산 고유벡터에 대한 닫힌 꼴로 계산한다.
- `profile_seeds.py`는 노트북에 없는 새 계산이다. PINN 실험이 아니며, 선형 모드 모형에 대한 결과이다.

## 해석할 때 주의할 점

- 이 계산들은 기존 실험 결과를 바꾸지 않는다. 보고서의 실험 수치는 모두 노트북 출력이나 이전 보고서에서 왔다.
- `profile_seeds.py`의 결과는 예비 결과이다. 모드를 20개로 자른 오차, 정답 자료($201$ 격자)의 이산화 오차, 잡음 진폭을 1로 둔 가정이 들어 있다. 미지수 수가 관측값 수에 비해 작지 않은 경우(센서 9 \~ 16개의 B2)에는 $\chi^2_1$ 기준의 구간이 신뢰 구간으로서 보정이 맞지 않는다.
