# D. 참고문헌 목록과 확인 기록

대상은 두 가지이다. 하나는 수정본 보고서 `docs/PINN_파동방정식_오차분석_보고서.docx`(원본 `docs/report_src/report.md`)의 참고문헌 [1] \~ [19]이다. 다른 하나는 추가 실험 계획(C 문서)에서만 언급한 문헌이다.

## 0. 확인 방법과 한계

- **서지 확인.** 웹 검색 결과로 다음 항목을 대조하였다: 저자, 제목, 학술지(또는 학회·출판사), 권·호, 쪽(또는 논문 번호), 연도, DOI. 근거로 쓴 것은 검색 결과에 나온 출판사·학회 목록, PubMed, arXiv 목록, 도서관 목록, 학술 색인 사이트이다.
- **원 페이지를 직접 열지 못하였다.** 이 작업 환경에서는 doi.org, api.crossref.org, export.arxiv.org에 접속하지 못하였다(프록시에서 HTTP 403). 웹 페이지를 여는 보조 도구도 출판사 사이트에 연결하지 못하였다. 따라서 아래에서 "확인"은 모두 "검색 결과로 확인"이라는 뜻이다.
- **확인하지 못한 항목은 목록에 쓰지 않았다.** 검색에서 확인되지 않은 DOI, 쪽 번호, 게재 정보는 뺐다. 그래서 일부 항목에는 DOI가 없다.
- **내용은 초록 수준까지만 확인하였다.** 어떤 문헌도 본문 전체를 읽지 않았다. 보고서에서 문헌을 근거로 삼은 문장은 다음 둘 중 하나만 확인하였다. 2절 표의 "인용 근거" 열에 어느 쪽인지 적었다.
  - 검색 결과에 나온 초록이나 요지와 맞는가.
  - 교재의 표준 내용인가.
- **본문 인용과 목록의 일치.** 보고서 원본에는 인용을 `[@키]`로 적는다. 빌드할 때 `docs/report_src/cite.py`가 처음 인용된 순서로 번호를 매기고 목록을 만든다.
  - 목록에 없는 키를 인용하면 빌드가 멈춘다.
  - 목록에만 있고 인용되지 않은 항목이 있으면 그 사실을 출력한다.
  - 마지막 빌드 출력은 "19 references cited"였다. 목록의 19개가 모두 본문에서 인용되었다는 뜻이다.

## 1. 보고서 참고문헌 (IEEE 형식, 본문 인용 순서)

\[1\] M. Raissi, P. Perdikaris, and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," *J. Comput. Phys.*, vol. 378, pp. 686–707, 2019, doi: 10.1016/j.jcp.2018.10.045.

\[2\] L. C. Evans, *Partial Differential Equations*, 2nd ed., Graduate Studies in Mathematics, vol. 19. Providence, RI, USA: American Mathematical Society, 2010.

\[3\] R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations: Steady-State and Time-Dependent Problems*. Philadelphia, PA, USA: SIAM, 2007.

\[4\] Y. Qian, Y. Zhang, Y. Huang, and S. Dong, "Physics-informed neural networks for approximating dynamic (hyperbolic) PDEs of second order in time: Error analysis and algorithms," *J. Comput. Phys.*, vol. 495, Art. no. 112527, 2023.

\[5\] T. De Ryck and S. Mishra, "Numerical analysis of physics-informed neural networks and related models in physics-informed machine learning," *Acta Numerica*, vol. 33, pp. 633–713, 2024, doi: 10.1017/S0962492923000089.

\[6\] S. Mishra and R. Molinaro, "Estimates on the generalization error of physics-informed neural networks for approximating PDEs," arXiv:2006.16144, 2020. (IMA J. Numer. Anal. 게재본의 권·쪽은 확인하지 못함)

\[7\] M. Tancik, P. P. Srinivasan, B. Mildenhall, *et al.*, "Fourier features let networks learn high frequency functions in low dimensional domains," in *Advances in Neural Information Processing Systems*, vol. 33, 2020.

\[8\] S. Wang, S. Sankaran, and P. Perdikaris, "Respecting causality for training physics-informed neural networks," *Comput. Methods Appl. Mech. Eng.*, vol. 421, Art. no. 116813, 2024.

\[9\] C. Wu, M. Zhu, Q. Tan, Y. Kartha, and L. Lu, "A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks," *Comput. Methods Appl. Mech. Eng.*, vol. 403, Art. no. 115671, 2023, doi: 10.1016/j.cma.2022.115671.

\[10\] A. B. Owen, *Monte Carlo Theory, Methods and Examples*, 2013. [Online]. Available: https://artowen.su.domains/mc/

\[11\] P. Rathore, W. Lei, Z. Frangella, L. Lu, and M. Udell, "Challenges in training PINNs: A loss landscape perspective," in *Proc. 41st Int. Conf. Machine Learning (ICML)*, PMLR, vol. 235, pp. 42159–42191, 2024.

\[12\] S. Wang, Y. Teng, and P. Perdikaris, "Understanding and mitigating gradient flow pathologies in physics-informed neural networks," *SIAM J. Sci. Comput.*, vol. 43, no. 5, pp. A3055–A3081, 2021.

\[13\] S. Wang, X. Yu, and P. Perdikaris, "When and why PINNs fail to train: A neural tangent kernel perspective," *J. Comput. Phys.*, vol. 449, Art. no. 110768, 2022, doi: 10.1016/j.jcp.2021.110768.

\[14\] J. Bai, G.-R. Liu, A. Gupta, L. Alzubaidi, X.-Q. Feng, and Y. Gu, "Physics-informed radial basis network (PIRBN): A local approximating neural network for solving nonlinear partial differential equations," arXiv:2304.06234, 2023.

\[15\] S. Wang, H. Wang, and P. Perdikaris, "On the eigenvector bias of Fourier feature networks: From regression to solving multi-scale PDEs with physics-informed neural networks," *Comput. Methods Appl. Mech. Eng.*, vol. 384, Art. no. 113938, 2021, doi: 10.1016/j.cma.2021.113938.

\[16\] R.-E. Plessix, "A review of the adjoint-state method for computing the gradient of a functional with geophysical applications," *Geophys. J. Int.*, vol. 167, no. 2, pp. 495–503, 2006, doi: 10.1111/j.1365-246X.2006.02978.x.

\[17\] G. Golub and V. Pereyra, "Separable nonlinear least squares: The variable projection method and its applications," *Inverse Problems*, vol. 19, no. 2, p. R1, 2003.

\[18\] J. Kaipio and E. Somersalo, "Statistical inverse problems: Discretization, model reduction and inverse crimes," *J. Comput. Appl. Math.*, vol. 198, no. 2, pp. 493–504, 2007, doi: 10.1016/j.cam.2005.09.027.

\[19\] A. Raue *et al.*, "Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood," *Bioinformatics*, vol. 25, no. 15, pp. 1923–1929, 2009, doi: 10.1093/bioinformatics/btp358.

## 2. 항목별 확인 기록

"뺀 것" 열에는 검색으로 확인하지 못해서 목록에 쓰지 않은 항목을 적었다.

| 번호 | 분류 | 보고서에서의 역할 (인용 위치) | 검색으로 확인한 서지 | 뺀 것 | 인용 근거 |
|---|---|---|---|---|---|
| [1] | PINN 기초 | PINN의 정의 (초록, 1.1절) | J. Comput. Phys. 378, 686–707, 2019, DOI | — | 초록 수준 |
| [2] | PDE 이론 | 에너지 방법의 출처 (1.2절, 4장) | AMS GSM 19, 2판, 2010, ISBN 978-0-8218-4974-3 | 정리의 쪽·절 번호(보고서에도 쓰지 않음) | 교재의 표준 내용 |
| [3] | FDM | 수렴 이론, Lax 동등성 정리 (1.2절, 3.6절) | SIAM, 2007, ISBN 978-0-898716-29-0, xiv+339쪽 | DOI(검색 결과에 없음), 장 번호 | 교재의 표준 내용 |
| [4] | PINN 오차 이론 | 파동방정식을 포함한 2계 쌍곡형 PDE의 PINN 오차 분석 (1.2절, 4장) | J. Comput. Phys. 495, 논문 번호 112527, 2023, 저자 4명 | DOI | 초록 수준. 초록에 따르면 해·시간 미분·기울기의 오차를 상계하고, 표준 PINN과 다른 형태의 손실을 제안한다. 그 손실과 이 보고서의 초기 기울기 손실이 같은지는 대조하지 않았다 |
| [5] | PINN 오차 이론 | 오차를 최적화·근사·일반화 오차로 나누는 틀 (1.2절, 3.6절 표, 4장, 4.5절) | Acta Numerica 33, 633–713, 2024, DOI, arXiv:2402.10926 | — | 초록 수준 |
| [6] | PINN 오차 이론 | 학습 오차와 점의 수로 일반화 오차를 상계하는 이론 (1.2절, 4장, 4.5절) | arXiv:2006.16144 (3판, 2023년 12월) | 학술지(IMA J. Numer. Anal.) 게재본의 권·호·쪽·연도·DOI. 이전 판의 "43(1), 1–43 (2023)"은 확인하지 못해 뺐다 | 초록 수준 |
| [7] | 입력층 | random Fourier feature (3.1절 표, 6.4절) | Advances in NeurIPS 33 (NeurIPS 2020), 저자 Tancik, Srinivasan, Mildenhall 외 | 쪽 번호, 나머지 저자 | 초록 수준. $B_{ka}\sim N(0,2^{2})$는 노트북의 설정이다 |
| [8] | 학습 기법 | 인과성 가중치 (3.3절) | Comput. Methods Appl. Mech. Eng. 421, 116813, 2024. arXiv:2203.07404는 제목이 "Respecting causality is all you need ..."로 다르다 | DOI | 초록 수준. 보고서의 가중치 식은 노트북 코드에서 옮긴 것이고, 논문의 식과는 대조하지 않았다 |
| [9] | 학습 기법 | 잔차 기반 적응 추출(RAD) (3.4절) | Comput. Methods Appl. Mech. Eng. 403, 115671, 2023, DOI, arXiv:2207.10289 | — | 초록 수준. 인과성 가중치를 곱한 것은 이 프로젝트의 구현임을 3.4절에 적었다 |
| [10] | 몬테카를로 | 자기정규화 중요도 표본 추정의 $O(1/n)$ 편향과 일치성 (3.4절) | 온라인 책 artowen.su.domains/mc/. 다른 논문의 참고문헌에도 같은 주소로 인용되어 있다. 이 책에서 가져온 강의 자료에 자기정규화 중요도 표본 절이 있다 | 장·절 번호 | 표준 결과(해당 쪽은 열람하지 않음) |
| [11] | 최적화 | PINN 손실의 악조건·비볼록성 (3.6절 표) | ICML 2024, PMLR 235, 42159–42191, arXiv:2402.01868 | — | 초록 수준 |
| [12] | 최적화 | 손실 항 사이 기울기의 불균형 (6.2절) | SIAM J. Sci. Comput. 43(5), A3055–A3081, 2021(색인 사이트 목록), arXiv:2001.04536 | DOI(SIAM 페이지가 검색되지 않음) | 초록 수준 |
| [13] | 최적화 | NTK 관점에서 손실 항별 수렴 속도의 차이 (6.2절) | J. Comput. Phys. 449, 110768, 2022, DOI, arXiv:2007.14527 | — | 초록 수준 |
| [14] | 입력층 | RBF 층을 쓴 PINN의 선행 연구 (6.4절) | arXiv:2304.06234, 저자 6명 | 학술지 게재 정보 | 초록 수준 |
| [15] | 입력층 | 다중 척도 문제에서 Fourier feature의 성질 (6.4절) | Comput. Methods Appl. Mech. Eng. 384, 113938, 2021, DOI, arXiv:2012.10047 | — | 초록 수준 |
| [16] | 역문제 방법 | 구현하지 않은 대안인 수반 상태법 (7.2절) | Geophys. J. Int. 167(2), 495–503, 2006, DOI | — | 초록 수준 |
| [17] | 역문제 방법 | 구현하지 않은 대안인 변수 사영 (7.2절) | Inverse Problems 19(2), R1, 2003 | DOI, 끝 쪽 | 초록 수준 |
| [18] | 역문제 검증 | inverse crime의 뜻 (7.3절) | J. Comput. Appl. Math. 198(2), 493–504, 2007, DOI | — | 초록 수준 |
| [19] | 식별 가능성 | 프로파일로 식별 가능성을 판정하는 방법과 구조적·실용적 식별 가능성의 구분 (부록 C.4) | Bioinformatics 25(15), 1923–1929, 2009, DOI(PubMed 기록) | 없음. 저자가 7명이라 IEEE 규칙에 따라 "Raue *et al.*"로 줄였다 | 초록 수준 |

## 3. 이전 판 참고문헌과 달라진 점

- **형식.** 이전 판은 APA에 가까운 형식으로 6개를 적었다. 수정본은 IEEE 형식으로 19개를 적고, 본문 인용 순서로 번호를 매겼다.
- **이전 판의 6개는 모두 남겼다.** Qian 외 [4], De Ryck–Mishra [5], Mishra–Molinaro [6], Wang–Sankaran–Perdikaris [8], Wu 외 [9], Rathore 외 [11]이다.
- **Mishra–Molinaro는 학술지판 대신 arXiv판으로 적었다.** 위 [6]의 "뺀 것" 열과 같다.
- **13개를 추가하였다.** 이전 판 본문에서 출처 없이 쓰인 내용에 출처를 단 것이다.
  - 해당 내용: PINN의 정의, 에너지 방법, Lax 동등성 정리, Fourier feature, 자기정규화 중요도 표본, 손실 균형, RBF 입력층, 수반 상태법, 변수 사영, inverse crime, 프로파일에 의한 식별 가능성 판정.
  - 지시서 7항이 지정한 7개(Raissi 2019, Wang 2021, Wang 2022, Wu 2023, Tancik 2020, Evans, LeVeque)가 모두 들어 있다.
- **포괄 인용을 문장별 인용으로 바꾸었다.** 이전 판에는 "[1--3]에서 체계적으로 다루어진다" 같은 포괄 인용이 있었다(A 문서 I1).

## 4. 보고서에는 없고 C 문서에서만 언급한 문헌

C 문서는 저자와 연도로 인용하였다. 그중 [Golub–Pereyra 2003], [Plessix 2006], [Raue et al. 2009]는 보고서의 [17], [16], [19]와 같다. 나머지 세 개는 연구 ②의 새로움에 대한 위험(C 문서 4절)을 설명하는 데만 쓰였다. 세 개 모두 서지와 초록의 요지만 확인하였고, 본문은 읽지 않았다.

- H. Liu and G. Uhlmann, "Determining both sound speed and internal source in thermo- and photo-acoustic tomography," *Inverse Problems*, vol. 31, no. 10, Art. no. 105005, 2015, doi: 10.1088/0266-5611/31/10/105005.
  - 확인한 것: 검색 결과로 권·호·논문 번호·DOI를 확인하였다. arXiv:1502.01172도 있다.
  - 초록 요지: 파속과 내부 원천을 함께 정할 수 있는 충분조건을 준다. 예를 들어 파속이 상수이고 원천이 한 변수에 무관한 경우이다.
- P. Stefanov and G. Uhlmann, "Instability of the linearized problem in multiwave tomography of recovery both the source and the speed," arXiv:1211.6217, 2012.
  - 확인한 것: 검색 결과에는 *Inverse Problems and Imaging*에 실릴 예정이라고 나오지만, 권·쪽은 확인하지 못하였다.
  - 초록 요지: 원천과 파속을 함께 복원하는 문제를 선형화하면 불안정하다.
  - 주의: 초록은 "source" 대신 열 흡수(thermal absorption)라는 말을 쓴다. 이 구분이 중요하면 본문을 확인해야 한다.
- A. Kirsch and O. Scherzer, "Simultaneous reconstructions of absorption density and wave speed with photoacoustic measurements," *SIAM J. Appl. Math.*, vol. 72, no. 5, pp. 1508–1523, 2012, doi: 10.1137/110849055.
  - 확인한 것: 검색 결과로 서지와 DOI를 확인하였다. arXiv:1109.5795도 있다.
  - 초록 요지: 흡수 밀도와 파속을 함께 재구성하는 방법을 제시한다.

## 5. 검토 중 서지는 확인했으나 어디에도 인용하지 않은 문헌

- C. Bardos, G. Lebeau, and J. Rauch, "Sharp sufficient conditions for the observation, control, and stabilization of waves from the boundary," *SIAM J. Control Optim.*, vol. 30, no. 5, pp. 1024–1065, 1992.
  - 확인한 것: 다른 논문의 참고문헌 목록과 ProQuest 목록으로 서지만 확인하였다. DOI는 확인하지 못하였다.
  - 쓸 수 있는 곳: 파동의 관측 가능성(기하학적 제어 조건)에 관한 고전 결과이다. 연구 ②에서 "어떤 관측이면 충분한가"를 이론적으로 다룰 때 출발점의 후보가 된다.
  - 주의 [추론]: 이 결과는 경계나 영역에서 관측하는 경우를 다룬다. 이 프로젝트의 센서는 점이므로 그대로 적용할 수 없다.

## 6. 남은 확인 작업 (권장)

1. **학교 도서관이나 출판사 페이지에서 직접 확인할 것.**
   - [6]의 학술지 게재 정보. 확인되면 학술지판으로 바꾼다.
   - [14]의 학술지 게재 여부.
   - [7]의 쪽 번호.
   - [3], [4], [8], [12], [17]의 DOI.
2. **보고서의 논리를 받치는 핵심 문헌 세 개는 본문을 읽고 4장과 대조할 것.** [4] Qian 외, [5] De Ryck–Mishra, [6] Mishra–Molinaro이다. 특히 [4]가 제안한 손실 형태가 이 보고서의 초기 기울기 손실과 같은지 확인할 필요가 있다.
3. **연구 ②를 계속한다면 먼저 읽을 것.** 4절의 세 문헌과 [19] Raue 외이다.
4. **목록을 고치는 방법.** `docs/report_src/cite.py`의 `REFS`를 고치고 다음 명령으로 보고서를 다시 만든다.

```bash
bash docs/report_src/build.sh
```
