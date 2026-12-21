# 인공지능의 겨울을 넘어: 퍼셉트론(AND, OR) → XOR 실패 → 2층 신경망 + 오차역전파로 해결
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])           # 입력 네 개
DATA = {"AND": np.array([0, 0, 0, 1]),
        "OR":  np.array([0, 1, 1, 1]),
        "XOR": np.array([0, 1, 1, 0])}

# ---------- ① 퍼셉트론 (1958, 뉴런 하나) ----------
def step(z):                                               # 0 보다 크면 1, 아니면 0
    return (z > 0).astype(int)

def train_perceptron(y, lr=0.1, epochs=20):
    w = np.zeros(2); b = 0.0                               # 손잡이(가중치)와 편향
    for ep in range(epochs):
        errors = 0
        for xi, ti in zip(X, y):
            out = step(xi @ w + b)                         # 곱하고 더하고 판단
            err = ti - out                                 # 정답 - 예측
            w += lr * err * xi                             # 틀린 만큼 손잡이 조정
            b += lr * err
            errors += abs(err)
        if errors == 0:                                    # 네 개 모두 맞으면 끝
            return w, b, ep + 1
    return w, b, None                                      # 끝내 못 맞춤

for name in ("AND", "OR", "XOR"):
    w, b, ep = train_perceptron(DATA[name])
    pred = step(X @ w + b)
    print(f"[퍼셉트론] {name}: 예측 {pred}, 정답 {DATA[name]}, "
          f"w={np.round(w, 2)}, b={b:.2f}, " + (f"{ep}번째 반복에 학습 완료" if ep else "실패 (직선 하나로 불가)"))

# ---------- ② 2층 신경망 + 오차역전파 (1986) ----------
def sigmoid(z):                                            # 부드러운 계단 함수 (미분 가능)
    return 1 / (1 + np.exp(-z))

rng = np.random.default_rng(0)
W1 = rng.normal(0, 1, (2, 2)); b1 = np.zeros(2)            # 입력 2 → 은닉 뉴런 2
W2 = rng.normal(0, 1, (2, 1)); b2 = np.zeros(1)            # 은닉 2 → 출력 1
y = DATA["XOR"].reshape(-1, 1)
lr = 1.0

for ep in range(10001):
    # 순전파: 입력 → 은닉층 → 출력
    h = sigmoid(X @ W1 + b1)
    out = sigmoid(h @ W2 + b2)
    loss = np.mean((out - y) ** 2)
    # 역전파: 출력 오차를 거꾸로 보내 각 손잡이의 책임 계산
    d_out = (out - y) * out * (1 - out)
    d_h = (d_out @ W2.T) * h * (1 - h)
    # 경사 하강법: 책임만큼 손잡이 조정
    W2 -= lr * h.T @ d_out;  b2 -= lr * d_out.sum(0)
    W1 -= lr * X.T @ d_h;    b1 -= lr * d_h.sum(0)
    if ep in (0, 1000, 5000, 10000):
        print(f"[2층 신경망] 반복 {ep:5d}: 오차 {loss:.4f}, 출력 {np.round(out.ravel(), 2)}")

print("[2층 신경망] XOR 최종 판정:", (out.ravel() > 0.5).astype(int), "정답", DATA["XOR"])
