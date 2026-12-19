"""1차원 정상 열전달: -u'' = eps(x), u(0)=1, u(1)=e  —  FDM · FEM · FVM 비교"""
import numpy as np

E = np.e
def exact_A(x, eps=1.0):                      # 상수 열원
    return 1 + (E - 1 + eps / 2) * x - eps * x**2 / 2
src_B = lambda x: np.pi**2 * np.sin(np.pi * x)  # 비균일 열원
exact_B = lambda x: 1 + (E - 1) * x + np.sin(np.pi * x)

def fdm(N, f):                     # N개 절점 (양 끝 포함)
    x = np.linspace(0, 1, N); h = x[1] - x[0]
    A = np.zeros((N, N)); b = f(x) * h**2
    for i in range(1, N - 1):
        A[i, i - 1:i + 2] = [-1, 2, -1]
    A[0, 0] = A[-1, -1] = 1; b[0], b[-1] = 1, E
    return x, np.linalg.solve(A, b), A

def fem(N, f, nq=3):               # 선형 요소 N-1개
    x = np.linspace(0, 1, N); h = x[1] - x[0]
    K = np.zeros((N, N)); F = np.zeros(N)
    gp, gw = np.polynomial.legendre.leggauss(nq)
    for e in range(N - 1):
        K[e:e + 2, e:e + 2] += np.array([[1, -1], [-1, 1]]) / h
        xq = x[e] + (gp + 1) * h / 2; w = gw * h / 2
        F[e] += np.sum(w * f(xq) * (x[e + 1] - xq) / h)
        F[e + 1] += np.sum(w * f(xq) * (xq - x[e]) / h)
    for i, val in [(0, 1.0), (N - 1, E)]:          # 디리클레 조건
        F -= K[:, i] * val; K[i, :] = 0; K[:, i] = 0; K[i, i] = 1; F[i] = val
    return x, np.linalg.solve(K, F), K

def fvm(M, f):                     # 셀 M개, 셀 중심값
    dx = 1 / M; xc = (np.arange(M) + 0.5) * dx
    A = np.zeros((M, M)); b = f(xc) * dx
    for P in range(M):
        if P > 0:     A[P, P] += 1 / dx; A[P, P - 1] -= 1 / dx
        if P < M - 1: A[P, P] += 1 / dx; A[P, P + 1] -= 1 / dx
    A[0, 0] += 2 / dx;  b[0] += 2 / dx * 1.0       # 왼쪽 벽: 반 셀 거리
    A[-1, -1] += 2 / dx; b[-1] += 2 / dx * E       # 오른쪽 벽
    return xc, np.linalg.solve(A, b), A

if __name__ == "__main__":
    fA = lambda x: np.ones_like(x)
    for name, (x, u, _) in [("FDM", fdm(5, fA)), ("FEM", fem(5, fA)), ("FVM", fvm(4, fA))]:
        print(name, "A  max err", np.abs(u - exact_A(x)).max())
    for name, solver, ex in [("FDM", fdm, exact_B), ("FEM", fem, exact_B), ("FVM", fvm, exact_B)]:
        errs = []
        for n in (5, 9, 17, 33):
            m = n if name != "FVM" else n - 1
            x, u, _ = solver(m, src_B); errs.append(np.abs(u - ex(x)).max())
        r = [np.log2(errs[i] / errs[i + 1]) for i in range(3)]
        print(name, "B errs", ["%.2e" % e for e in errs], "order", np.round(r, 2))
