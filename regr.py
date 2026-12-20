import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


# Задание 1
area_small = np.array([5., 6., 7., 8., 9., 10., 11., 12., 13., 14.])
price_small = np.array([1.6, 1.5, 1.9, 2.2, 2.1, 2.4, 2.8, 2.7, 3.2, 3.1])

a_mean = area_small.mean()
y_mean = price_small.mean()
w = ((area_small - a_mean) * (price_small - y_mean)).sum() / ((area_small - a_mean) ** 2).sum()
b = y_mean - w * a_mean

print("=== Задание 1 ===")
print(f"w = {w:.6f}, b = {b:.6f}")
print(f"y_hat = {b:.4f} + {w:.4f} * a")
print(f"Прогноз для A (5 соток): {b + w*5:.4f}")
print(f"Прогноз для B (6 соток): {b + w*6:.4f}")
print(f"Прогноз для 10.5 соток: {b + w*10.5:.4f}")

model_1 = LinearRegression().fit(area_small.reshape(-1, 1), price_small)
pred_small = model_1.predict(area_small.reshape(-1, 1))
print(f"LinearRegression: w={model_1.coef_[0]:.6f}, b={model_1.intercept_:.6f}")
for k, v in evaluate(price_small, pred_small).items():
    print(f"  {k} = {v:.6f}")

plt.figure()
plt.scatter(area_small, price_small)
plt.plot(area_small, pred_small, color="red")
plt.xlabel("Площадь, сотки"); plt.ylabel("Цена, млн руб.")
plt.savefig("task1.png", dpi=100); plt.close()


# Задание 2
print("\n=== Задание 2 ===")
y_true_a = np.arange(10., 110., 10.)
y_pred_a = y_true_a + 1.
print("Случай 1 (высокий R2):")
for k, v in evaluate(y_true_a, y_pred_a).items():
    print(f"  {k} = {v:.4f}")
print(f"  MAE в тыс. руб. = {mean_absolute_error(y_true_a, y_pred_a)*1000:.0f}")

y_true_b = np.array([2.00, 2.01, 2.02, 2.03, 2.04])
y_pred_b = y_true_b + 0.01
print("Случай 2 (низкий R2):")
for k, v in evaluate(y_true_b, y_pred_b).items():
    print(f"  {k} = {v:.4f}")
print(f"  MAE в тыс. руб. = {mean_absolute_error(y_true_b, y_pred_b)*1000:.0f}")


# Основной набор
rng = np.random.default_rng(42)
n = 500
area = rng.uniform(5., 25., n)
distance = rng.uniform(5., 50., n)
electricity = rng.integers(0, 2, n)

X = pd.DataFrame({"area_sotka": area, "distance_km": distance, "electricity": electricity})
for j in range(1, 6):
    X[f"noise_{j}"] = rng.normal(size=n)

y = pd.Series(
    1.5 + 0.18*area - 0.025*distance + 0.4*electricity + rng.normal(0., 0.25, n),
    name="price_mln"
)

train_idx, hold_idx = train_test_split(np.arange(n), test_size=0.4, random_state=42)
val_idx, test_idx = train_test_split(hold_idx, test_size=0.5, random_state=42)

X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

print(f"\nРазбиение: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")


# Задание 3
print("\n=== Задание 3 ===")
print(X_train.describe().to_string())
print(f"Средняя цена train: {y_train.mean():.4f}")

m1 = LinearRegression().fit(X_train[["area_sotka"]], y_train)
base = DummyRegressor(strategy="mean").fit(X_train[["area_sotka"]], y_train)

print(f"Модель: w={m1.coef_[0]:.6f}, b={m1.intercept_:.6f}")
for name, Xd, yd in [("train", X_train, y_train), ("val", X_val, y_val)]:
    p = m1.predict(Xd[["area_sotka"]])
    pb = base.predict(Xd[["area_sotka"]])
    print(f"{name} модель:")
    for k, v in evaluate(yd, p).items(): print(f"  {k} = {v:.6f}")
    print(f"{name} базовая:")
    for k, v in evaluate(yd, pb).items(): print(f"  {k} = {v:.6f}")

plt.figure()
plt.scatter(X_train["area_sotka"], y_train, alpha=0.5)
plt.xlabel("Площадь, сотки"); plt.ylabel("Цена")
plt.savefig("task3_area.png", dpi=100); plt.close()

plt.figure()
plt.scatter(X_train["distance_km"], y_train, alpha=0.5)
plt.xlabel("Расстояние, км"); plt.ylabel("Цена")
plt.savefig("task3_distance.png", dpi=100); plt.close()


# Задание 4
print("\n=== Задание 4 ===")
m2 = LinearRegression().fit(X_train[["area_sotka", "distance_km"]], y_train)
print(f"2 признака: w={m2.coef_}, b={m2.intercept_:.6f}")
for k, v in evaluate(y_val, m2.predict(X_val[["area_sotka", "distance_km"]])).items():
    print(f"  {k} = {v:.6f}")

m3 = LinearRegression().fit(X_train[["area_sotka", "distance_km", "electricity"]], y_train)
print(f"3 признака: w={m3.coef_}, b={m3.intercept_:.6f}")
for k, v in evaluate(y_val, m3.predict(X_val[["area_sotka", "distance_km", "electricity"]])).items():
    print(f"  {k} = {v:.6f}")


# Задание 5
print("\n=== Задание 5 ===")
pred_val = m3.predict(X_val[["area_sotka", "distance_km", "electricity"]])
resid = y_val - pred_val
print(f"Остатки: mean={resid.mean():.6f}, std={resid.std():.6f}")

plt.figure(); plt.hist(resid, bins=20)
plt.xlabel("Остаток"); plt.savefig("task5_hist.png", dpi=100); plt.close()

plt.figure(); plt.scatter(pred_val, resid, alpha=0.5)
plt.axhline(0, color="red")
plt.xlabel("Прогноз"); plt.ylabel("Остаток")
plt.savefig("task5_scatter.png", dpi=100); plt.close()


# Задание 6
print("\n=== Задание 6 ===")
candidates = {
    "площадь": ["area_sotka"],
    "площадь+расстояние": ["area_sotka", "distance_km"],
    "все3": ["area_sotka", "distance_km", "electricity"],
    "все3+шум": ["area_sotka", "distance_km", "electricity"] + [f"noise_{j}" for j in range(1, 6)],
}

best_name, best_rmse = None, float("inf")
for name, feats in candidates.items():
    m = LinearRegression().fit(X_train[feats], y_train)
    rmse = np.sqrt(mean_squared_error(y_val, m.predict(X_val[feats])))
    print(f"  {name}: RMSE(val) = {rmse:.6f}")
    if rmse < best_rmse:
        best_rmse, best_name = rmse, name
print(f"Лучший: {best_name}")


# Задание 7
print("\n=== Задание 7 ===")
best_feats = candidates[best_name]
X_ft = pd.concat([X_train, X_val])
y_ft = pd.concat([y_train, y_val])
final = LinearRegression().fit(X_ft[best_feats], y_ft)
print(f"b={final.intercept_:.6f}, w={final.coef_}")
for k, v in evaluate(y_test, final.predict(X_test[best_feats])).items():
    print(f"  {k} = {v:.6f}")


# Задание 8
print("\n=== Задание 8 ===")
try:
    hp = pd.read_csv("hprice1.csv")
    feats = ["lotsize", "sqrft", "bdrms"]
    hp_Xtr, hp_Xte, hp_ytr, hp_yte = train_test_split(
        hp[feats], hp["price"], test_size=0.3, random_state=42
    )
    hm = LinearRegression().fit(hp_Xtr, hp_ytr)
    print(f"b={hm.intercept_:.6f}, w={hm.coef_}")
    for k, v in evaluate(hp_yte, hm.predict(hp_Xte)).items():
        print(f"  {k} = {v:.6f}")
except FileNotFoundError:
    print("hprice1.csv не найден")