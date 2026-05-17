"""
Unit-тесты для модуля kur2_summer_v2.py
Запуск: python test_kur2.py
(pytest не требуется)
"""

import sys
import numpy as np

sys.path.insert(0, '.')
from main import (
    band_power, hjorth_params, normalize_epochs,
    map_label_to_command, generate_dataset,
    simulate_eeg_epoch, preprocess_eeg,
    extract_features, compute_csp_filters,
    run_realtime_simulation, train_svm,
    N_CHANNELS, N_POINTS, N_CLASSES, SAMPLES_PER_CLASS, FS, N_CSP_PAIRS,
)
from sklearn.model_selection import train_test_split

# ─── мини-фреймворк ──────────────────────────────────────────────────────────
_passed = 0
_failed = 0

def group(name):
    print(f"\n─── {name} ───")

def check(name, condition, details=""):
    global _passed, _failed
    if condition:
        print(f"  v  {name}")
        _passed += 1
    else:
        suffix = f": {details}" if details else ""
        print(f"  X  {name}{suffix}")
        _failed += 1

# ─── подготовка данных (один раз) ────────────────────────────────────────────
np.random.seed(42)
t      = np.arange(N_POINTS) / FS
sine   = np.sin(2 * np.pi * 10 * t)
noise  = np.random.randn(N_POINTS)
epoch0 = simulate_eeg_epoch(0)

print("Подготовка данных для тестов...", end=" ", flush=True)
np.random.seed(42)
X_raw, y    = generate_dataset()
X_pre       = preprocess_eeg(X_raw)
X_tr, X_te, y_tr, y_te = train_test_split(
    X_pre, y, test_size=0.2, stratify=y, random_state=42)
pairs       = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
csps        = [compute_csp_filters(X_tr, y_tr, a, b) for a, b in pairs]
X_train_f   = extract_features(X_tr, csps)
clf, scaler = train_svm(X_train_f, y_tr)
print("готово.")

# ══════════════════════════════════════════════════════════════════════════════
# 1. band_power
# ══════════════════════════════════════════════════════════════════════════════
group("band_power (4 теста)")
mu   = band_power(sine, 8, 12)
beta = band_power(sine, 20, 30)
check("синус 10 Гц: мощность в mu-полосе > beta в 10 раз",
      mu > beta * 10, f"mu={mu:.2f}, beta={beta:.4f}")
check("синус вне своей полосы ≈ 0",
      beta < 0.1, f"beta={beta:.4f}")
check("мощность всегда неотрицательна",
      band_power(noise, 1, 40) >= 0)
check("широкая полоса содержит больше мощности чем узкая",
      band_power(noise, 1, 40) > band_power(noise, 10, 12))

# ══════════════════════════════════════════════════════════════════════════════
# 2. hjorth_params
# ══════════════════════════════════════════════════════════════════════════════
group("hjorth_params (5 тестов)")
a_s, m_s, c_s = hjorth_params(sine)
a_n, m_n, c_n = hjorth_params(noise)
check("синус: сложность близка к 1 (диапазон 0.8-1.5)",
      0.8 < c_s < 1.5, f"c_sine={c_s:.3f}")
check("белый шум: сложность > сложности синуса",
      c_n > c_s, f"c_noise={c_n:.2f}, c_sine={c_s:.2f}")
check("активность равна дисперсии сигнала",
      abs(a_s - float(np.var(sine))) < 1e-6)
check("все три параметра положительны (шум)",
      a_n > 0 and m_n > 0 and c_n > 0)
a1, _, _ = hjorth_params(sine)
a2, _, _ = hjorth_params(2 * sine)
check("удвоение амплитуды увеличивает активность в 4 раза",
      abs(a2 / a1 - 4.0) < 0.01, f"ratio={a2/a1:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 3. normalize_epochs
# ══════════════════════════════════════════════════════════════════════════════
group("normalize_epochs (3 теста)")
normed = normalize_epochs(epoch0[np.newaxis])[0]
means  = normed.mean(axis=-1)
stds   = normed.std(axis=-1)
check("среднее ≈ 0 для каждого из 8 каналов",
      np.all(np.abs(means) < 1e-6),
      f"макс отклонение={np.abs(means).max():.2e}")
check("std ≈ 1 для каждого из 8 каналов",
      np.all(np.abs(stds - 1.0) < 1e-5),
      f"макс отклонение={np.abs(stds - 1).max():.2e}")
check("форма массива не изменилась",
      normed.shape == (N_CHANNELS, N_POINTS))

# ══════════════════════════════════════════════════════════════════════════════
# 4. map_label_to_command
# ══════════════════════════════════════════════════════════════════════════════
group("map_label_to_command (6 тестов)")
check("метка 0 -> команда close",    map_label_to_command(0).type == "close")
check("метка 1 -> команда open",     map_label_to_command(1).type == "open")
check("метка 2 -> команда pronate",  map_label_to_command(2).type == "pronate")
check("метка 3 -> команда supinate", map_label_to_command(3).type == "supinate")
check("все команды: hand = right",
      all(map_label_to_command(i).hand == "right" for i in range(N_CLASSES)))
check("все команды: value = 1.0",
      all(map_label_to_command(i).value == 1.0 for i in range(N_CLASSES)))

# ══════════════════════════════════════════════════════════════════════════════
# 5. generate_dataset
# ══════════════════════════════════════════════════════════════════════════════
group("generate_dataset (4 теста)")
X_check, y_check = generate_dataset()
check(f"всего {N_CLASSES * SAMPLES_PER_CLASS} образцов",
      X_check.shape[0] == N_CLASSES * SAMPLES_PER_CLASS,
      f"получено {X_check.shape[0]}")
check(f"форма каждого образца: ({N_CHANNELS}, {N_POINTS})",
      X_check.shape[1] == N_CHANNELS and X_check.shape[2] == N_POINTS)
check(f"классы сбалансированы: по {SAMPLES_PER_CLASS} образцов",
      all(np.sum(y_check == i) == SAMPLES_PER_CLASS for i in range(N_CLASSES)))
check("метки в диапазоне [0, 3]",
      y_check.min() == 0 and y_check.max() == N_CLASSES - 1)

# ══════════════════════════════════════════════════════════════════════════════
# 6. simulate_eeg_epoch
# ══════════════════════════════════════════════════════════════════════════════
group("simulate_eeg_epoch (3 теста)")
ep = simulate_eeg_epoch(0)
check(f"форма: ({N_CHANNELS}, {N_POINTS})",
      ep.shape == (N_CHANNELS, N_POINTS), f"получено {ep.shape}")
check("нет NaN или Inf",
      not np.any(np.isnan(ep)) and not np.any(np.isinf(ep)))
np.random.seed(0); e0 = simulate_eeg_epoch(0)
np.random.seed(0); e1 = simulate_eeg_epoch(1)
check("разные классы дают разные сигналы", not np.allclose(e0, e1))

# ══════════════════════════════════════════════════════════════════════════════
# 7. compute_csp_filters
# ══════════════════════════════════════════════════════════════════════════════
group("compute_csp_filters (2 теста)")
W = compute_csp_filters(X_tr, y_tr, 0, 1)
check(f"форма CSP-матрицы: ({N_CHANNELS}, {2 * N_CSP_PAIRS})",
      W.shape == (N_CHANNELS, 2 * N_CSP_PAIRS), f"получено {W.shape}")
check("нет NaN в фильтрах", not np.any(np.isnan(W)))

# ══════════════════════════════════════════════════════════════════════════════
# 8. run_realtime_simulation
# ══════════════════════════════════════════════════════════════════════════════
group("run_realtime_simulation (2 теста)")
rt_results = run_realtime_simulation(clf, scaler, csps, n_windows=20)
max_lat    = max(r.latency_ms for r in rt_results)
check(f"задержка <= 200 мс (макс = {max_lat:.2f} мс)", max_lat <= 200.0)
check("количество результатов = количеству окон (20)", len(rt_results) == 20)

# ══════════════════════════════════════════════════════════════════════════════
# Итог
# ══════════════════════════════════════════════════════════════════════════════
total = _passed + _failed
print(f"\n{'=' * 46}")
print(f"  Итого: {_passed} пройдено   {_failed} провалено   из {total}")
print(f"  Покрытие: {_passed}/{total} = {100 * _passed // total}%")
if _failed == 0:
    print("  Все тесты пройдены успешно!")
else:
    print("  Есть провалившиеся тесты — проверь код!")
    sys.exit(1)
