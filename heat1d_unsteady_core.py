import numpy as np
E = np.e
def u_exact(x, t):  # 이론해 (α = ε = 1)
    u = 1 + (E-1)*x + x*(1-x)/2
    for n in range(1, 200, 2):
        u -= 4/(n*np.pi)**3*np.sin(n*np.pi*x)*np.exp(-(n*np.pi)**2*t)
    return u
def fdm(N):  # M = I
    h = 1/N; n = N-1; x = np.linspace(0, 1, N+1)[1:-1]
    K = (2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))/h**2
    F = np.ones(n); F[0] += 1/h**2; F[-1] += E/h**2
    return x, np.eye(n), K, F
def fem(N):  # 질량 행렬 (h/6)[[2,1],[1,2]]
    h = 1/N; M = np.zeros((N+1, N+1)); K = M.copy(); F = np.zeros(N+1)
    for e in range(N):
        i = [e, e+1]
        M[np.ix_(i, i)] += h/6*np.array([[2, 1], [1, 2]])
        K[np.ix_(i, i)] += np.array([[1, -1], [-1, 1]])/h
        F[i] += h/2
    I = np.arange(1, N)
    F = F[I] - K[I, 0]*1 - K[I, N]*E
    return np.linspace(0, 1, N+1)[I], M[np.ix_(I, I)], K[np.ix_(I, I)], F
def fvm(N):  # M = Δx·I, 벽 옆 셀 2/Δx
    d = 1/N; x = (np.arange(N)+0.5)*d; K = np.zeros((N, N))
    for P in range(N-1):
        K[P:P+2, P:P+2] += np.array([[1, -1], [-1, 1]])/d
    F = d*np.ones(N)
    K[0, 0] += 2/d; F[0] += 2/d; K[-1, -1] += 2/d; F[-1] += 2*E/d
    return x, d*np.eye(N), K, F
def march(x, M, K, F, dt, T, th):  # θ-방법
    u = 1 + (E-1)*x
    A = M + th*dt*K; B = M - (1-th)*dt*K
    for _ in range(round(T/dt)):
        u = np.linalg.solve(A, B@u + dt*F)
    return u
N = 10; dt = 0.4/N**2  # r = 0.4
for name, b in (("FDM", fdm), ("FEM", fem), ("FVM", fvm)):
    x, M, K, F = b(N)
    for s, th in (("양해법", 0), ("음해법", 1), ("CN", 0.5)):
        if name == "FEM" and th == 0: continue  # 일관 질량은 r ≲ 1/6
        u = march(x, M, K, F, dt, 0.1, th)
        print(name, s, f"{abs(u - u_exact(x, 0.1)).max():.2e}")
