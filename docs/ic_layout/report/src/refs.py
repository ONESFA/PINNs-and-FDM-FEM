"""연구보고서의 참고문헌 목록과 인용 번호 매기기 (IEEE 형식).

지난 보고서의 목록(docs/report_src/cite.py 의 REFS)을 고치지 않고 불러 쓰고, 이 보고서에서 새로 인용한 문헌만 더한다.
이미 있는 항목에 DOI 나 공식 주소만 보탠 것은 ADDENDA 에 따로 둔다. 같은 문헌을 두 번 적지 않는다.
서지는 웹 검색 결과에 나온 출판사, 학회, arXiv, 도서관 목록과 대조했다. 확인하지 못한 것은 적지 않거나 그렇다고 적었다.

사용: python3 refs.py 입력.md 출력.md
  본문의 [@키] 와 [@키1; @키2] 를 처음 나온 순서의 번호로 바꾸고 {{REFERENCES}} 자리에 목록을 넣는다.
  목록에 없는 키가 있으면 멈춘다. 목록에 있으나 인용하지 않은 새 항목이 있어도 멈춘다.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "report_src")))
import cite  # noqa: E402  (지난 보고서의 목록. 읽기만 한다)

NEW = {
    "strauss2008": "W. A. Strauss, *Partial Differential Equations: An Introduction*, 2nd ed. Hoboken, NJ, USA: Wiley, 2008, ISBN 978-0-470-05456-7.",
    "bardos1992": 'C. Bardos, G. Lebeau, and J. Rauch, "Sharp sufficient conditions for the observation, control, and stabilization of waves from the boundary," *SIAM J. Control Optim.*, vol. 30, no. 5, pp. 1024--1065, 1992, doi: 10.1137/0330055.',
    "zuazua2005": 'E. Zuazua, "Propagation, observation, and control of waves approximated by finite difference methods," *SIAM Rev.*, vol. 47, no. 2, pp. 197--243, 2005, doi: 10.1137/S0036144503432862.',
    "engl1996": "H. W. Engl, M. Hanke, and A. Neubauer, *Regularization of Inverse Problems*, Mathematics and Its Applications, vol. 375. Dordrecht, The Netherlands: Kluwer, 1996, ISBN 978-0-7923-4157-4.",
    "stefanov2012": 'P. Stefanov and G. Uhlmann, "Instability of the linearized problem in multiwave tomography of recovery both the source and the speed," arXiv:1211.6217, 2012. (Inverse Probl. Imaging 게재본의 권·쪽은 확인하지 못함)',
    "liu2015": 'H. Liu and G. Uhlmann, "Determining both sound speed and internal source in thermo- and photo-acoustic tomography," *Inverse Problems*, vol. 31, no. 10, Art. no. 105005, 2015, doi: 10.1088/0266-5611/31/10/105005.',
    "kirsch2012": 'A. Kirsch and O. Scherzer, "Simultaneous reconstructions of absorption density and wave speed with photoacoustic measurements," *SIAM J. Appl. Math.*, vol. 72, no. 5, pp. 1508--1523, 2012, doi: 10.1137/110849055.',
    "bellman1970": 'R. Bellman and K. J. Åström, "On structural identifiability," *Math. Biosci.*, vol. 7, no. 3--4, pp. 329--339, 1970, doi: 10.1016/0025-5564(70)90132-X.',
    "golubvanloan2013": "G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed. Baltimore, MD, USA: Johns Hopkins Univ. Press, 2013, ISBN 978-1-4214-0794-4.",
    "trefethen1997": "L. N. Trefethen and D. Bau III, *Numerical Linear Algebra*. Philadelphia, PA, USA: SIAM, 1997, ISBN 0-89871-361-7.",
    "hansen2010": "P. C. Hansen, *Discrete Inverse Problems: Insight and Algorithms*. Philadelphia, PA, USA: SIAM, 2010, doi: 10.1137/1.9780898718836.",
    "kay1993": "S. M. Kay, *Fundamentals of Statistical Signal Processing: Estimation Theory*. Englewood Cliffs, NJ, USA: Prentice Hall, 1993, ISBN 0-13-345711-7.",
    "rife1974": 'D. C. Rife and R. R. Boorstyn, "Single tone parameter estimation from discrete-time observations," *IEEE Trans. Inf. Theory*, vol. 20, no. 5, pp. 591--598, 1974, doi: 10.1109/TIT.1974.1055282.',
    "ucinski2005": "D. Uciński, *Optimal Measurement Methods for Distributed Parameter System Identification*. Boca Raton, FL, USA: CRC Press, 2005, ISBN 0-8493-2313-4.",
    "nocedal2006": "J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed. New York, NY, USA: Springer, 2006, doi: 10.1007/978-0-387-40065-5.",
    "kingma2015": 'D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. 3rd Int. Conf. Learning Representations (ICLR)*, 2015, arXiv:1412.6980.',
    "liu1989": 'D. C. Liu and J. Nocedal, "On the limited memory BFGS method for large scale optimization," *Math. Program.*, vol. 45, pp. 503--528, 1989, doi: 10.1007/BF01589116.',
    "lagaris1998": 'I. E. Lagaris, A. Likas, and D. I. Fotiadis, "Artificial neural networks for solving ordinary and partial differential equations," *IEEE Trans. Neural Netw.*, vol. 9, no. 5, pp. 987--1000, 1998, doi: 10.1109/72.712178.',
    "sukumar2022": 'N. Sukumar and A. Srivastava, "Exact imposition of boundary conditions with distance functions in physics-informed deep neural networks," *Comput. Methods Appl. Mech. Eng.*, vol. 389, Art. no. 114333, 2022, doi: 10.1016/j.cma.2021.114333.',
    "lu2021": 'L. Lu, R. Pestourie, W. Yao, Z. Wang, F. Verdugo, and S. G. Johnson, "Physics-informed neural networks with hard constraints for inverse design," *SIAM J. Sci. Comput.*, vol. 43, no. 6, pp. B1105--B1132, 2021, doi: 10.1137/21M1397908.',
    "rasht2022": 'M. Rasht-Behesht, C. Huber, K. Shukla, and G. E. Karniadakis, "Physics-informed neural networks (PINNs) for wave propagation and full waveform inversions," *J. Geophys. Res. Solid Earth*, vol. 127, no. 5, Art. no. e2021JB023120, 2022, doi: 10.1029/2021JB023120.',
    "wendland2005": "H. Wendland, *Scattered Data Approximation*, Cambridge Monographs on Applied and Computational Mathematics, vol. 17. Cambridge, U.K.: Cambridge Univ. Press, 2005, ISBN 978-0-521-84335-5.",
}

# 지난 목록에 DOI 가 없던 항목. 이번 검색에서 확인한 식별자나 공식 주소만 뒤에 붙인다
ADDENDA = {
    "evans2010": " ISBN 978-0-8218-4974-3. [Online]. Available: https://www.ams.org/bookpages/gsm-19-r",
    "leveque2007": " ISBN 978-0-898716-29-0. [Online]. Available: https://faculty.washington.edu/rjl/fdmbook/",
    "tancik2020": " [Online]. Available: https://papers.nips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html",
    "rathore2024": " [Online]. Available: https://proceedings.mlr.press/v235/rathore24a.html",
    "wang2021grad": " (같은 연구의 arXiv 판: arXiv:2001.04536)",
    "golub2003": " doi: 10.1088/0266-5611/19/2/201.",
}

assert not set(NEW) & set(cite.REFS), "지난 목록과 키가 겹친다"
assert set(ADDENDA) <= set(cite.REFS)
REFS = {k: v + ADDENDA.get(k, "") for k, v in cite.REFS.items()}
REFS.update(NEW)


def number(text):
    order = []

    def sub(m):
        nums = []
        for k in (k.strip().lstrip("@") for k in m.group(1).split(";")):
            if k not in REFS:
                raise SystemExit(f"목록에 없는 인용 키: {k}")
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        return "\\[" + ", ".join(str(n) for n in sorted(nums)) + "\\]"

    text = cite.CITE.sub(sub, text)
    if "{{REFERENCES}}" not in text:
        raise SystemExit("{{REFERENCES}} 자리가 없다")
    text = text.replace("{{REFERENCES}}", "\n\n".join(f"\\[{i}\\] {REFS[k]}" for i, k in enumerate(order, 1)))
    unused = sorted(set(NEW) - set(order))
    if unused:
        raise SystemExit("새 목록에 있으나 인용하지 않은 문헌: " + ", ".join(unused))
    return text, order


if __name__ == "__main__":
    out, order = number(open(sys.argv[1], encoding="utf-8").read())
    open(sys.argv[2], "w", encoding="utf-8").write(out)
    old = sum(k in cite.REFS for k in order)
    print(f"참고문헌 {len(order)}편 (지난 보고서에서 이어 쓴 것 {old}편, 새로 더한 것 {len(order) - old}편)")
