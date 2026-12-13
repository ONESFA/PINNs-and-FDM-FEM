"""Number the citations in report.md and write the reference list (IEEE style).

Usage: python3 cite.py report.md out.md

In report.md a citation is written as [@key] or [@key1; @key2]. Numbers are given in order of
first appearance, and {{REFERENCES}} is replaced by the numbered list. Every entry below was
checked against a search result or the publisher/arXiv listing; see docs/review/D_참고문헌.md
for how each one was checked and what is still unconfirmed.
"""
import re
import sys

REFS = {
    "raissi2019": 'M. Raissi, P. Perdikaris, and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations," *J. Comput. Phys.*, vol. 378, pp. 686--707, 2019, doi: 10.1016/j.jcp.2018.10.045.',
    "evans2010": "L. C. Evans, *Partial Differential Equations*, 2nd ed., Graduate Studies in Mathematics, vol. 19. Providence, RI, USA: American Mathematical Society, 2010.",
    "leveque2007": "R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations: Steady-State and Time-Dependent Problems*. Philadelphia, PA, USA: SIAM, 2007.",
    "qian2023": 'Y. Qian, Y. Zhang, Y. Huang, and S. Dong, "Physics-informed neural networks for approximating dynamic (hyperbolic) PDEs of second order in time: Error analysis and algorithms," *J. Comput. Phys.*, vol. 495, Art. no. 112527, 2023.',
    "deryck2024": 'T. De Ryck and S. Mishra, "Numerical analysis of physics-informed neural networks and related models in physics-informed machine learning," *Acta Numerica*, vol. 33, pp. 633--713, 2024, doi: 10.1017/S0962492923000089.',
    "mishra2020": 'S. Mishra and R. Molinaro, "Estimates on the generalization error of physics-informed neural networks for approximating PDEs," arXiv:2006.16144, 2020. (IMA J. Numer. Anal. 게재본의 권·쪽은 확인하지 못함)',
    "tancik2020": 'M. Tancik, P. P. Srinivasan, B. Mildenhall, *et al.*, "Fourier features let networks learn high frequency functions in low dimensional domains," in *Advances in Neural Information Processing Systems*, vol. 33, 2020.',
    "wang2024causal": 'S. Wang, S. Sankaran, and P. Perdikaris, "Respecting causality for training physics-informed neural networks," *Comput. Methods Appl. Mech. Eng.*, vol. 421, Art. no. 116813, 2024.',
    "wu2023": 'C. Wu, M. Zhu, Q. Tan, Y. Kartha, and L. Lu, "A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks," *Comput. Methods Appl. Mech. Eng.*, vol. 403, Art. no. 115671, 2023, doi: 10.1016/j.cma.2022.115671.',
    "owen2013": "A. B. Owen, *Monte Carlo Theory, Methods and Examples*, 2013. [Online]. Available: https://artowen.su.domains/mc/",
    "rathore2024": 'P. Rathore, W. Lei, Z. Frangella, L. Lu, and M. Udell, "Challenges in training PINNs: A loss landscape perspective," in *Proc. 41st Int. Conf. Machine Learning (ICML)*, PMLR, vol. 235, pp. 42159--42191, 2024.',
    "wang2021grad": 'S. Wang, Y. Teng, and P. Perdikaris, "Understanding and mitigating gradient flow pathologies in physics-informed neural networks," *SIAM J. Sci. Comput.*, vol. 43, no. 5, pp. A3055--A3081, 2021.',
    "wang2022ntk": 'S. Wang, X. Yu, and P. Perdikaris, "When and why PINNs fail to train: A neural tangent kernel perspective," *J. Comput. Phys.*, vol. 449, Art. no. 110768, 2022, doi: 10.1016/j.jcp.2021.110768.',
    "bai2023": 'J. Bai, G.-R. Liu, A. Gupta, L. Alzubaidi, X.-Q. Feng, and Y. Gu, "Physics-informed radial basis network (PIRBN): A local approximating neural network for solving nonlinear partial differential equations," arXiv:2304.06234, 2023.',
    "wang2021eig": 'S. Wang, H. Wang, and P. Perdikaris, "On the eigenvector bias of Fourier feature networks: From regression to solving multi-scale PDEs with physics-informed neural networks," *Comput. Methods Appl. Mech. Eng.*, vol. 384, Art. no. 113938, 2021, doi: 10.1016/j.cma.2021.113938.',
    "plessix2006": 'R.-E. Plessix, "A review of the adjoint-state method for computing the gradient of a functional with geophysical applications," *Geophys. J. Int.*, vol. 167, no. 2, pp. 495--503, 2006, doi: 10.1111/j.1365-246X.2006.02978.x.',
    "golub2003": 'G. Golub and V. Pereyra, "Separable nonlinear least squares: The variable projection method and its applications," *Inverse Problems*, vol. 19, no. 2, p. R1, 2003.',
    "kaipio2007": 'J. Kaipio and E. Somersalo, "Statistical inverse problems: Discretization, model reduction and inverse crimes," *J. Comput. Appl. Math.*, vol. 198, no. 2, pp. 493--504, 2007, doi: 10.1016/j.cam.2005.09.027.',
    "raue2009": 'A. Raue *et al.*, "Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood," *Bioinformatics*, vol. 25, no. 15, pp. 1923--1929, 2009, doi: 10.1093/bioinformatics/btp358.',
}

CITE = re.compile(r"\[(@[^\]\[]+)\]")


def main(src, dst):
    text = open(src, encoding="utf-8").read()
    order = []

    def number(match):
        keys = [k.strip().lstrip("@") for k in match.group(1).split(";")]
        nums = []
        for k in keys:
            if k not in REFS:
                raise SystemExit(f"unknown citation key: {k}")
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        return "\\[" + ", ".join(str(n) for n in sorted(nums)) + "\\]"

    text = CITE.sub(number, text)
    refs = "\n\n".join(f"\\[{i}\\] {REFS[k]}" for i, k in enumerate(order, 1))
    if "{{REFERENCES}}" not in text:
        raise SystemExit("no {{REFERENCES}} marker")
    text = text.replace("{{REFERENCES}}", refs)
    unused = sorted(set(REFS) - set(order))
    open(dst, "w", encoding="utf-8").write(text)
    print(f"{len(order)} references cited" + (f"; not cited: {', '.join(unused)}" if unused else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
