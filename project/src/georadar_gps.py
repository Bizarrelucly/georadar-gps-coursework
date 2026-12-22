import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DURATION = 100.0
GPS_INTERVAL = 1.0
GPR_INTERVAL = 0.2
GPS_NOISE_SIGMA = 0.25
MISSING_PROBABILITY = 0.12
MAX_GAP = 3.0
RANDOM_SEED = 42

def true_position(t):
    """Эталонная траектория в локальной декартовой системе координат."""
    t = np.asarray(t)
    return 1.5 * t, 8.0 * np.sin(t / 12.0)

def binary_search_lower_bound(times, target):
    """Индекс первого элемента times, который не меньше target."""
    left, right = 0, len(times)
    while left < right:
        middle = (left + right) // 2
        if times[middle] < target:
            left = middle + 1
        else:
            right = middle
    return left

def sequential_search_lower_bound(times, target):
    """Последовательный поиск нижней границы для сравнения алгоритмов."""
    for i, value in enumerate(times):
        if value >= target:
            return i
    return len(times)

def interpolate_position(times, x, y, target_time, max_gap=MAX_GAP):
    """Линейная интерполяция; None возвращается при невозможности привязки."""
    if len(times) < 2 or target_time < times[0] or target_time > times[-1]:
        return None
    right = binary_search_lower_bound(times, target_time)
    if right < len(times) and times[right] == target_time:
        return float(x[right]), float(y[right])
    if right == 0 or right >= len(times):
        return None
    left = right - 1
    dt = times[right] - times[left]
    if dt <= 0 or dt > max_gap:
        return None
    alpha = (target_time - times[left]) / dt
    return (float(x[left] + alpha * (x[right] - x[left])),
            float(y[left] + alpha * (y[right] - y[left])))

def nearest_position(times, x, y, target_time, max_gap=MAX_GAP):
    """Координаты ближайшей по времени GPS-точки в допустимом временном окне."""
    if len(times) == 0 or target_time < times[0] or target_time > times[-1]:
        return None
    right = binary_search_lower_bound(times, target_time)
    candidates = []
    if right < len(times):
        candidates.append(right)
    if right > 0:
        candidates.append(right - 1)
    nearest = min(candidates, key=lambda i: abs(times[i] - target_time))
    if abs(times[nearest] - target_time) > max_gap:
        return None
    return float(x[nearest]), float(y[nearest])

def generate_data(seed=RANDOM_SEED, missing_probability=MISSING_PROBABILITY,
                  gps_interval=GPS_INTERVAL, noise_sigma=GPS_NOISE_SIGMA):
    rng = np.random.default_rng(seed)
    gps_times = np.arange(0.0, DURATION + gps_interval / 2, gps_interval)
    gx, gy = true_position(gps_times)
    gx = gx + rng.normal(0.0, noise_sigma, len(gps_times))
    gy = gy + rng.normal(0.0, noise_sigma, len(gps_times))
    keep = rng.random(len(gps_times)) >= missing_probability
    keep[0], keep[-1] = True, True
    gps = pd.DataFrame({"time": gps_times[keep], "x": gx[keep], "y": gy[keep]})
    gpr_times = np.arange(0.0, DURATION + GPR_INTERVAL / 2, GPR_INTERVAL)
    return gps, gpr_times

def georeference(gps, gpr_times, max_gap=MAX_GAP, method="interpolation"):
    times = gps["time"].to_numpy()
    x, y = gps["x"].to_numpy(), gps["y"].to_numpy()
    rows = []
    for t in gpr_times:
        if method == "nearest":
            pos = nearest_position(times, x, y, t, max_gap)
        else:
            pos = interpolate_position(times, x, y, t, max_gap)
        rows.append((t, np.nan, np.nan, False) if pos is None
                    else (t, pos[0], pos[1], True))
    return pd.DataFrame(rows, columns=["time", "x", "y", "valid"])

def calculate_metrics(result):
    valid = result[result["valid"]]
    if valid.empty:
        return {"count": 0, "coverage": 0.0, "mae": np.nan,
                "rmse": np.nan, "max_error": np.nan}
    rx, ry = true_position(valid["time"].to_numpy())
    error = np.hypot(valid["x"].to_numpy() - rx,
                     valid["y"].to_numpy() - ry)
    return {"count": len(valid), "coverage": len(valid) / len(result) * 100,
            "mae": float(np.mean(error)),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "max_error": float(np.max(error))}

def benchmark_search_algorithms():
    """Измеряет время поиска; фактические значения зависят от компьютера."""
    times = np.arange(10_000, dtype=float)
    queries = np.linspace(0, 9_999, 2_000)
    start = time.perf_counter()
    for target in queries:
        binary_search_lower_bound(times, target)
    binary_elapsed = time.perf_counter() - start
    start = time.perf_counter()
    for target in queries:
        sequential_search_lower_bound(times, target)
    sequential_elapsed = time.perf_counter() - start
    print("Бинарный поиск, с:", round(binary_elapsed, 6))
    print("Последовательный поиск, с:", round(sequential_elapsed, 6))
    if binary_elapsed > 0:
        print("Отношение времени:", round(sequential_elapsed / binary_elapsed, 2))

def build_plots(gps, result, figures_dir):
    valid = result[result["valid"]]
    plt.figure(figsize=(9, 5))
    plt.plot(valid["x"], valid["y"], label="Привязанные трассы")
    plt.scatter(gps["x"], gps["y"], s=18, label="GPS-измерения")
    plt.xlabel("X, м")
    plt.ylabel("Y, м")
    plt.title("Пространственная привязка георадарных трасс")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "trajectory.png", dpi=160)
    plt.close()

    rx, ry = true_position(valid["time"].to_numpy())
    err = np.hypot(valid["x"].to_numpy() - rx,
                   valid["y"].to_numpy() - ry)
    plt.figure(figsize=(9, 4))
    plt.plot(valid["time"], err)
    plt.xlabel("Время, с")
    plt.ylabel("Ошибка, м")
    plt.title("Погрешность пространственной привязки")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(figures_dir / "error_plot.png", dpi=160)
    plt.close()

def main():
    output_dir = Path(__file__).resolve().parents[1]
    data_dir = output_dir / "data"
    figures_dir = output_dir / "results" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    gps, gpr_times = generate_data()
    result = georeference(gps, gpr_times)
    metrics = calculate_metrics(result)
    nearest_result = georeference(gps, gpr_times, max_gap=1.5, method="nearest")
    nearest_metrics = calculate_metrics(nearest_result)
    gps.to_csv(data_dir / "gps_data.csv", index=False)
    result.to_csv(data_dir / "georadar_georeferencing.csv", index=False)
    build_plots(gps, result, figures_dir)
    print("GPS-измерений:", len(gps))
    print("Георадарных трасс:", len(gpr_times))
    print("Успешно привязано:", metrics["count"])
    print("Доля привязки, %:", round(metrics["coverage"], 2))
    print("MAE, м:", round(metrics["mae"], 4))
    print("RMSE, м:", round(metrics["rmse"], 4))
    print("Максимальная ошибка, м:", round(metrics["max_error"], 4))
    print("Ближайшая GPS-точка — MAE, м:", round(nearest_metrics["mae"], 4))
    print("Ближайшая GPS-точка — RMSE, м:", round(nearest_metrics["rmse"], 4))
    benchmark_search_algorithms()

if __name__ == "__main__":
    main()