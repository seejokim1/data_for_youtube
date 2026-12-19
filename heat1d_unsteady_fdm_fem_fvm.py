"""
1차원 비정상 열전달(확산) 방정식 — FDM · FEM · FVM 통합 코드
    ∂u/∂t = α ∂²u/∂x² + ε ,   0 < x < 1,  t > 0
    u(0,t) = 1,  u(1,t) = e           (경계: 앞 영상의 정상 문제와 같음)
    u(x,0) = 1 + (e-1)x               (초기: 열원이 없던 때의 직선 분포)
t = 0 에 열원 ε 를 켜면 온도가 정상 상태 포물선 u_s(x) = 1 + (e-1)x + εx(1-x)/2 로 다가간다.

핵심 아이디어: 세 방법 모두 공간을 이산화하면 같은 꼴의 연립 상미분방정식이 된다.
    M du/dt + K u = F          (M: 질량 행렬, K: 강성(확산) 행렬, F: 열원 + 경계 항)
이것을 θ-방법 하나로 시간 적분한다.
    (M + θΔt K) u^{n+1} = (M − (1−θ)Δt K) u^n + Δt F
    θ = 0 : 양해법(FTCS, Explicit Euler)   θ = 1 : 음해법(BTCS, Implicit Euler)   θ = 1/2 : Crank–Nicolson
(seejokim.org 수치해석 11장의 FTCS · BTCS · CN 식을 행렬 꼴로 묶은 것)
"""
import numpy as np

E = np.e


# ───────────────────────── 이론해 (정답지) ─────────────────────────
def u_steady(x, eps=1.0):
    return 1 + (E - 1) * x + eps * x * (1 - x) / 2


def u_exact(x, t, eps=1.0, alpha=1.0, nterms=199):
    """u = u_s(x) − Σ_{n 홀수} 4ε/(nπ)³ sin(nπx) exp(−n²π²αt)"""
    u = u_steady(x, eps)
    for n in range(1, nterms + 1, 2):
        u = u - 4 * eps / (n * np.pi) ** 3 * np.sin(n * np.pi * x) * np.exp(-(n * np.pi) ** 2 * alpha * t)
    return u


# ───────────────────── 공간 이산화: M, K, F 만들기 ─────────────────────
def build_fdm(N, alpha=1.0, eps=1.0):
    """절점 N+1개 중 안쪽 N-1개가 미지수.  M = I,  K = (α/h²)·tridiag(−1, 2, −1)"""
    h = 1.0 / N
    x = np.linspace(0, 1, N + 1)[1:-1]
    n = N - 1
    M = np.eye(n)
    K = (alpha / h**2) * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
    F = eps * np.ones(n)
    F[0] += alpha / h**2 * 1.0          # 왼쪽 경계 u0 = 1 이 오른쪽 변으로
    F[-1] += alpha / h**2 * E           # 오른쪽 경계 uN = e
    return x, M, K, F


def build_fem(N, alpha=1.0, eps=1.0, lumped=False):
    """선형 요소 N개.  요소 질량 (h/6)[[2,1],[1,2]], 요소 강성 (α/h)[[1,−1],[−1,1]]"""
    h = 1.0 / N
    xa = np.linspace(0, 1, N + 1)
    Mg = np.zeros((N + 1, N + 1)); Kg = np.zeros((N + 1, N + 1)); Fg = np.zeros(N + 1)
    me = h / 6 * np.array([[2, 1], [1, 2]]) if not lumped else h / 2 * np.eye(2)
    ke = alpha / h * np.array([[1, -1], [-1, 1]])
    for e in range(N):                                   # 조립(assembly)
        idx = [e, e + 1]
        Mg[np.ix_(idx, idx)] += me
        Kg[np.ix_(idx, idx)] += ke
        Fg[idx] += eps * h / 2
    ub = np.zeros(N + 1); ub[0], ub[-1] = 1.0, E         # 디리클레 값
    I = np.arange(1, N)                                  # 안쪽 절점
    F = Fg[I] - Kg[np.ix_(I, [0, N])] @ ub[[0, N]]       # 아는 값 이동 (경계 온도는 시간에 일정)
    return xa[I], Mg[np.ix_(I, I)], Kg[np.ix_(I, I)], F


def build_fvm(N, alpha=1.0, eps=1.0):
    """셀 N개, 셀 중심 미지수.  M = Δx·I,  면 플럭스 계수 α/Δx, 벽 옆 셀은 반 칸 → 2α/Δx"""
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    M = dx * np.eye(N)
    K = np.zeros((N, N))
    for P in range(N - 1):                               # 안쪽 면마다 두 셀에 더하기
        c = alpha / dx
        K[P, P] += c; K[P + 1, P + 1] += c; K[P, P + 1] -= c; K[P + 1, P] -= c
    F = eps * dx * np.ones(N)
    K[0, 0] += 2 * alpha / dx;  F[0] += 2 * alpha / dx * 1.0   # 왼쪽 벽
    K[-1, -1] += 2 * alpha / dx; F[-1] += 2 * alpha / dx * E    # 오른쪽 벽
    return x, M, K, F


# ───────────────────────── 시간 적분: θ-방법 ─────────────────────────
def theta_march(x, M, K, F, dt, t_end, theta, u0=None):
    """(M + θΔtK) u^{n+1} = (M − (1−θ)ΔtK) u^n + ΔtF  를 반복"""
    u = (1 + (E - 1) * x).copy() if u0 is None else u0.copy()
    A = M + theta * dt * K
    B = M - (1 - theta) * dt * K
    nsteps = int(round(t_end / dt))
    if theta == 0 and np.allclose(M, np.diag(np.diag(M))):      # 양해법 + 대각 M: 행렬 풀이 불필요
        Minv = 1 / np.diag(M)
        for _ in range(nsteps):
            u = u + dt * Minv * (F - K @ u)
    else:
        for _ in range(nsteps):
            u = np.linalg.solve(A, B @ u + dt * F)            # (실전: 3중 대각 → 토마스 알고리즘)
    return u


BUILD = {"FDM": build_fdm, "FEM": build_fem, "FVM": build_fvm}
SCHEME = {"Explicit": 0.0, "Implicit": 1.0, "Crank-Nicolson": 0.5}


if __name__ == "__main__":
    N, t_end = 10, 0.1
    h = 1 / N
    print("① 세 방법 × 세 시간 기법, t = 0.1 에서 이론해와의 최대 오차 (N = 10, r = αΔt/h² = 0.4)")
    dt = 0.4 * h**2
    for m, b in BUILD.items():
        x, M, K, F = b(N)
        row = []
        for s, th in SCHEME.items():
            if m == "FEM" and th == 0:                          # 일관 질량 FEM 양해법은 r ≤ 1/6 필요
                row.append(f"{s}: (r≤1/6 필요)")
                continue
            u = theta_march(x, M, K, F, dt, t_end, th)
            row.append(f"{s}: {np.abs(u - u_exact(x, t_end)).max():.2e}")
        print(f"  {m}:  " + ",  ".join(row))

    print("\n② 양해법 안정 조건 (FDM, N = 10, t = 0.5)")
    x, M, K, F = build_fdm(N)
    for r in (0.4, 0.5, 0.55, 0.6):
        u = theta_march(x, M, K, F, r * h**2, 0.5, 0.0)
        print(f"  r = {r:.2f}:  최대 오차 {np.abs(u - u_exact(x, 0.5)).max():.3e}")

    print("\n③ FEM 일관 질량 양해법: r = 0.16 (안정) vs 0.2 (불안정), t = 0.5")
    x, M, K, F = build_fem(N)
    for r in (0.16, 0.2):
        u = theta_march(x, M, K, F, r * h**2, 0.5, 0.0)
        print(f"  r = {r}:  최대 오차 {np.abs(u - u_exact(x, 0.5)).max():.3e}")

    print("\n④ 시간 정확도: Δt 를 반으로 → 오차 비 (FDM, N = 80 고정, t = 0.1)")
    Nf = 80
    x, M, K, F = build_fdm(Nf)
    ref = theta_march(x, M, K, F, 1e-5, 0.1, 0.5)          # 같은 격자의 아주 작은 Δt 해를 기준
    for s, th in (("Implicit", 1.0), ("Crank-Nicolson", 0.5)):
        errs = [np.abs(theta_march(x, M, K, F, dt_, 0.1, th) - ref).max() for dt_ in (0.01, 0.005, 0.0025)]
        print(f"  {s}: " + ", ".join(f"{e_:.2e}" for e_ in errs), " 비율", [float(round(errs[i] / errs[i + 1], 2)) for i in range(2)])

    print("\n⑤ 정상 상태로: 가운데 온도 u(0.5, t)")
    for t in (0.0, 0.05, 0.1, 0.2, 0.5):
        print(f"  t = {t}:  {u_exact(np.array([0.5]), t)[0]:.4f}   (정상 {u_steady(0.5):.4f})")

    print("\n⑥ 오래 지난 뒤(t = 2) 정상 상태 오차: FDM · FEM 은 0, FVM 은 Δx²/8")
    for m, b in BUILD.items():
        x, M, K, F = b(N)
        u = theta_march(x, M, K, F, 0.01, 2.0, 1.0)
        print(f"  {m}: {np.abs(u - u_steady(x)).max():.4f}")

    try:                                                       # 그래프 (matplotlib 이 있으면)
        import matplotlib.pyplot as plt
        xx = np.linspace(0, 1, 201)
        plt.figure(figsize=(7, 4.5))
        for t, c in zip((0.0, 0.02, 0.05, 0.1, 0.2, 0.5), ("k", "C0", "C1", "C2", "C3", "C4")):
            plt.plot(xx, u_exact(xx, t), c, lw=1.5, label=f"exact t={t}")
            if t > 0:
                x, M, K, F = build_fdm(N); plt.plot(x, theta_march(x, M, K, F, 0.001, t, 0.5), c + "o", ms=4)
                x, M, K, F = build_fvm(N); plt.plot(x, theta_march(x, M, K, F, 0.001, t, 0.5), c + "s", ms=4, mfc="none")
        plt.xlabel("x"); plt.ylabel("u"); plt.title("1D unsteady heat: o FDM, □ FVM (Crank-Nicolson)")
        plt.legend(fontsize=8); plt.tight_layout(); plt.savefig("heat1d_unsteady.png", dpi=120)
        print("\n그래프 저장: heat1d_unsteady.png")
    except ImportError:
        pass
