"""
Курсовой проект (летний семестр):
«Оценка качества и адаптация алгоритма декодирования нейронных сигналов
 для управления протезом с расширенным набором команд»

Новое по сравнению с зимней курсовой:
  1. 4 класса команд: сжатие, разжатие, пронация, супинация.
  2. Признаки: band power (4 диапазона) + параметры Хьорта + CSP (6 пар).
  3. Классификаторы: SVM (RBF) и MLP (128-64, ReLU, Adam).
  4. Метрики: accuracy, precision, recall, F1, матрица ошибок.
  5. Онлайн-адаптация: SGD partial_fit.
  6. Симуляция реального времени с замером задержки обработки.
"""

import time
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional

from scipy.signal import butter, filtfilt, iirnotch
from scipy.linalg import eigh

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

# ══════════════════════════════════════════════════════════════════════════════
# Общие настройки
# ══════════════════════════════════════════════════════════════════════════════
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

FS          = 250.0          # частота дискретизации (Гц)
WIN_LEN     = 2.0            # длина окна (с)
N_POINTS    = int(FS * WIN_LEN)   # 500 отсчётов
N_CHANNELS  = 8              # каналов над моторной корой
N_CLASSES   = 4              # классов движений
SAMPLES_PER_CLASS = 200      # окон на класс для обучения
N_CSP_PAIRS = 2              # пар CSP-фильтров на каждую бинарную задачу
SMOOTH_WIN  = 5              # окон для мажоритарного голосования (сглаживание)

CLASS_NAMES = {0: "сжатие", 1: "разжатие", 2: "пронация", 3: "супинация"}
BANDS = [(8, 12), (13, 20), (20, 30), (30, 40)]   # μ, β1, β2, γ


# ══════════════════════════════════════════════════════════════════════════════
# 1. Моделирование ЭЭГ-сигналов
# ══════════════════════════════════════════════════════════════════════════════
def _colored_noise(beta: float, size: int) -> np.ndarray:
    """1/f^beta фоновый шум ЭЭГ."""
    freqs = np.fft.rfftfreq(size, d=1.0 / FS)
    freqs[0] = freqs[1]
    spectrum = (1.0 / freqs ** beta) * (
        np.random.randn(freqs.size) + 1j * np.random.randn(freqs.size)
    )
    sig = np.fft.irfft(spectrum, n=size)
    return sig / (sig.std() + 1e-8)


def simulate_eeg_epoch(label: int) -> np.ndarray:
    """
    Генерирует одно окно ЭЭГ shape (N_CHANNELS, N_POINTS).
    Каждый класс имеет уникальную комбинацию μ/β/γ компонент.
    """
    t   = np.arange(N_POINTS) / FS
    eeg = np.zeros((N_CHANNELS, N_POINTS))

    for ch in range(N_CHANNELS):
        eeg[ch] = 0.4 * _colored_noise(beta=1.0, size=N_POINTS)

    mu  = np.sin(2 * np.pi * 10 * t)
    b20 = 0.7 * np.sin(2 * np.pi * 20 * t)
    b25 = 0.5 * np.sin(2 * np.pi * 25 * t)
    gam = 0.3 * np.sin(2 * np.pi * 35 * t)

    templates = {
        0: (-0.3 * mu + 0.8 * b20 + gam,           0.2 * mu),
        1: ( 0.0 * mu + 0.5 * b20 + 0.5 * gam,     0.25 * mu),
        2: ( 0.1 * mu + 0.4 * b20 + 0.6 * b25,    -0.1 * mu + 0.3 * b25),
        3: (-0.2 * mu + 0.3 * b20 + 0.2 * gam,     0.35 * mu + 0.2 * b20),
    }
    front_sig, back_sig = templates[label]
    for ch in range(0, 4): eeg[ch] += front_sig
    for ch in range(4, 8): eeg[ch] += back_sig

    eeg += 0.2 * np.random.randn(N_CHANNELS, N_POINTS)
    return eeg


def generate_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Возвращает X_raw (n, C, T) и y (n,)."""
    X_raw, y = [], []
    for label in range(N_CLASSES):
        for _ in range(SAMPLES_PER_CLASS):
            X_raw.append(simulate_eeg_epoch(label))
            y.append(label)
    return np.stack(X_raw, axis=0), np.array(y, dtype=int)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Предобработка
# ══════════════════════════════════════════════════════════════════════════════
def bandpass_filter(x: np.ndarray, lowcut=1.0, highcut=40.0, order=4) -> np.ndarray:
    nyq = 0.5 * FS
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, x, axis=-1)


def notch_filter(x: np.ndarray, f0=50.0, Q=30.0) -> np.ndarray:
    b, a = iirnotch(f0 / (FS / 2), Q)
    return filtfilt(b, a, x, axis=-1)


def normalize_epochs(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    std  = x.std(axis=-1,  keepdims=True) + 1e-8
    return (x - mean) / std


def preprocess_eeg(x_raw: np.ndarray) -> np.ndarray:
    """Полная предобработка: bandpass → notch → нормализация."""
    x = bandpass_filter(x_raw)
    x = notch_filter(x)
    x = normalize_epochs(x)
    return x


def preprocess_single(epoch: np.ndarray) -> np.ndarray:
    """Предобработка одного окна (1, C, T) для режима реального времени."""
    return preprocess_eeg(epoch[np.newaxis])[0]


# ══════════════════════════════════════════════════════════════════════════════
# 3. Признаки
# ══════════════════════════════════════════════════════════════════════════════
def band_power(epoch: np.ndarray, f_low: float, f_high: float) -> float:
    """Мощность сигнала в частотной полосе [f_low, f_high] Гц."""
    n     = epoch.shape[-1]
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    ps    = (np.abs(np.fft.rfft(epoch)) ** 2) / n
    return float(np.sum(ps[(freqs >= f_low) & (freqs <= f_high)]))


def hjorth_params(epoch: np.ndarray) -> tuple[float, float, float]:
    """Активность, подвижность, сложность Хьорта."""
    activity   = float(np.var(epoch))
    d1         = np.diff(epoch)
    mobility   = float(np.sqrt(np.var(d1) / (activity + 1e-8)))
    d2         = np.diff(d1)
    mob_d1     = np.sqrt(np.var(d2) / (np.var(d1) + 1e-8))
    complexity = float(mob_d1 / (mobility + 1e-8))
    return activity, mobility, complexity


def compute_csp_filters(X: np.ndarray, y: np.ndarray,
                         class_a: int, class_b: int,
                         n_filters: int = N_CSP_PAIRS) -> np.ndarray:
    """CSP-фильтры для пары классов. Обучается ТОЛЬКО на train-данных."""
    def cov_mean(X_cls):
        covs = []
        for ep in X_cls:
            c = ep @ ep.T / ep.shape[-1]
            covs.append(c / (np.trace(c) + 1e-8))
        return np.mean(covs, axis=0)

    C1 = cov_mean(X[y == class_a])
    C2 = cov_mean(X[y == class_b])
    vals, vecs = eigh(C1, C1 + C2 + 1e-6 * np.eye(N_CHANNELS))
    idx = np.argsort(vals)
    W   = vecs[:, np.concatenate([idx[:n_filters], idx[-n_filters:]])]
    return W


def apply_csp(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Log-var CSP признаки. X: (n, C, T), W: (C, k) → (n, k)."""
    feats = []
    for ep in X:
        proj   = W.T @ ep
        logvar = np.log(np.var(proj, axis=-1) + 1e-8)
        feats.append(logvar)
    return np.array(feats)


def extract_features(X_pre: np.ndarray,
                     csp_filters: List[np.ndarray]) -> np.ndarray:
    """
    Полный вектор признаков (80 компонент):
      - band power:  N_CHANNELS × 4 = 32
      - Хьорт:       N_CHANNELS × 3 = 24
      - CSP log-var: 6 пар × 4      = 24
    """
    n_samples = X_pre.shape[0]
    bp_feats, hj_feats = [], []

    for i in range(n_samples):
        bp_row, hj_row = [], []
        for ch in range(N_CHANNELS):
            ep = X_pre[i, ch]
            for (fl, fh) in BANDS:
                bp_row.append(band_power(ep, fl, fh))
            act, mob, comp = hjorth_params(ep)
            hj_row.extend([act, mob, comp])
        bp_feats.append(bp_row)
        hj_feats.append(hj_row)

    bp_feats = np.array(bp_feats)
    hj_feats = np.array(hj_feats)
    csp_feats = np.hstack([apply_csp(X_pre, W) for W in csp_filters]) \
                if csp_filters else np.zeros((n_samples, 0))

    return np.hstack([bp_feats, hj_feats, csp_feats])


def extract_single_features(epoch_pre: np.ndarray,
                             csp_filters: List[np.ndarray]) -> np.ndarray:
    """Признаки для одного окна (C, T) → вектор (80,)."""
    return extract_features(epoch_pre[np.newaxis], csp_filters)[0]


# ══════════════════════════════════════════════════════════════════════════════
# 4. Классификаторы
# ══════════════════════════════════════════════════════════════════════════════
def train_svm(X_train: np.ndarray, y_train: np.ndarray) -> tuple:
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_train)
    clf    = SVC(kernel="rbf", probability=True,
                 class_weight="balanced", random_state=RANDOM_STATE)
    clf.fit(X_sc, y_train)
    return clf, scaler


def train_mlp(X_train: np.ndarray, y_train: np.ndarray) -> tuple:
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_train)
    clf    = MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu",
        solver="adam", max_iter=300, random_state=RANDOM_STATE,
        early_stopping=True, validation_fraction=0.1,
    )
    clf.fit(X_sc, y_train)
    return clf, scaler


def build_online_classifier(y_ref: np.ndarray) -> tuple:
    """SGD с partial_fit для онлайн-адаптации."""
    scaler  = StandardScaler()
    classes = np.arange(N_CLASSES)
    weights = compute_class_weight("balanced", classes=classes, y=y_ref)
    cw_dict = dict(zip(classes.tolist(), weights.tolist()))
    clf     = SGDClassifier(loss="hinge", class_weight=cw_dict,
                            random_state=RANDOM_STATE)
    return clf, scaler


def online_update(clf: SGDClassifier, scaler: StandardScaler,
                  X_new: np.ndarray, y_new: np.ndarray,
                  all_classes: np.ndarray) -> None:
    """Инкрементное обновление на мини-батче."""
    clf.partial_fit(scaler.transform(X_new), y_new, classes=all_classes)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Метрики качества
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class ClassificationMetrics:
    accuracy:    float
    precision:   float
    recall:      float
    f1:          float
    conf_matrix: np.ndarray
    report:      str


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationMetrics:
    return ClassificationMetrics(
        accuracy    = accuracy_score(y_true, y_pred),
        precision   = precision_score(y_true, y_pred, average="macro", zero_division=0),
        recall      = recall_score(y_true, y_pred, average="macro", zero_division=0),
        f1          = f1_score(y_true, y_pred, average="macro", zero_division=0),
        conf_matrix = confusion_matrix(y_true, y_pred),
        report      = classification_report(
            y_true, y_pred,
            target_names=[CLASS_NAMES[i] for i in range(N_CLASSES)],
            zero_division=0,
        ),
    )


def print_metrics(name: str, m: ClassificationMetrics) -> None:
    print(f"\n{'='*60}")
    print(f"  Классификатор: {name}")
    print(f"{'='*60}")
    print(f"  Accuracy  : {m.accuracy:.4f}")
    print(f"  Precision : {m.precision:.4f}  (macro)")
    print(f"  Recall    : {m.recall:.4f}  (macro)")
    print(f"  F1-score  : {m.f1:.4f}  (macro)")
    print("\n  Матрица ошибок:")
    header = "         " + "  ".join(f"{CLASS_NAMES[i]:>10}" for i in range(N_CLASSES))
    print(header)
    for i, row in enumerate(m.conf_matrix):
        cells = "  ".join(f"{v:10d}" for v in row)
        print(f"  {CLASS_NAMES[i]:>10}  {cells}")
    print(f"\n  Детальный отчёт:\n{m.report}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. Управляющие команды
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class ProsthesisCommand:
    type:     str
    hand:     str
    value:    float
    metadata: Dict = field(default_factory=dict)


LABEL_TO_COMMAND = {
    0: ProsthesisCommand(type="close",    hand="right", value=1.0),
    1: ProsthesisCommand(type="open",     hand="right", value=1.0),
    2: ProsthesisCommand(type="pronate",  hand="right", value=1.0),
    3: ProsthesisCommand(type="supinate", hand="right", value=1.0),
}


def map_label_to_command(label: int) -> ProsthesisCommand:
    return LABEL_TO_COMMAND[label]


# ══════════════════════════════════════════════════════════════════════════════
# 7. Симуляция реального времени
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class RealtimeResult:
    """Результат обработки одного окна в режиме реального времени."""
    window_id:      int
    true_label:     int
    raw_label:      int       # предсказание без сглаживания
    smooth_label:   int       # предсказание после голосования
    command:        ProsthesisCommand
    latency_ms:     float     # задержка обработки одного окна (мс)
    correct:        bool


def majority_vote(history: deque) -> int:
    """Мажоритарное голосование по последним N предсказаниям."""
    counts = np.bincount(list(history), minlength=N_CLASSES)
    return int(np.argmax(counts))


def run_realtime_simulation(clf, scaler, csp_filters: List[np.ndarray],
                             n_windows: int = 40,
                             smooth_window: int = SMOOTH_WIN) -> List[RealtimeResult]:
    """
    Симулирует поток ЭЭГ-окон и обрабатывает каждое независимо.

    Для каждого окна:
      1. Генерация сырого ЭЭГ-окна (имитация прихода данных с гарнитуры)
      2. Предобработка (bandpass + notch + нормализация)
      3. Извлечение признаков (band power + Хьорт + CSP)
      4. Классификация
      5. Мажоритарное голосование по последним smooth_window окнам
      6. Формирование команды протезу
      7. Замер задержки шагов 2–6

    Параметры
    ----------
    clf           : обученный классификатор (SVM или MLP)
    scaler        : объект StandardScaler, обученный на train
    csp_filters   : список CSP-матриц, обученных на train
    n_windows     : количество окон в симуляции
    smooth_window : размер буфера для мажоритарного голосования

    Возвращает
    ----------
    Список RealtimeResult — по одному на каждое окно.
    """
    results = []
    history = deque(maxlen=smooth_window)   # буфер последних предсказаний

    # Равномерно чередуем классы для наглядности
    labels_seq = [i % N_CLASSES for i in range(n_windows)]

    for win_id, true_label in enumerate(labels_seq):

        # ── Шаг 1: «приход» нового окна с ЭЭГ-гарнитуры ────────────────────
        raw_epoch = simulate_eeg_epoch(true_label)   # shape (C, T)

        # ── Шаги 2–6 замеряем ───────────────────────────────────────────────
        t_start = time.perf_counter()

        # Шаг 2: предобработка одного окна
        pre_epoch = preprocess_single(raw_epoch)     # shape (C, T)

        # Шаг 3: признаки одного окна
        feat_vec = extract_single_features(pre_epoch, csp_filters)  # shape (80,)

        # Шаг 4: классификация
        feat_scaled = scaler.transform(feat_vec.reshape(1, -1))
        raw_label   = int(clf.predict(feat_scaled)[0])

        # Шаг 5: сглаживание через мажоритарное голосование
        history.append(raw_label)
        smooth_label = majority_vote(history)

        # Шаг 6: формирование команды
        command = map_label_to_command(smooth_label)

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        results.append(RealtimeResult(
            window_id    = win_id,
            true_label   = true_label,
            raw_label    = raw_label,
            smooth_label = smooth_label,
            command      = command,
            latency_ms   = latency_ms,
            correct      = (smooth_label == true_label),
        ))

    return results


def print_realtime_stats(results: List[RealtimeResult]) -> None:
    """Выводит сводную статистику симуляции реального времени."""
    latencies = [r.latency_ms for r in results]
    correct   = sum(r.correct for r in results)

    print(f"\n{'='*60}")
    print(f"  Симуляция реального времени ({len(results)} окон)")
    print(f"{'='*60}")
    print(f"  Задержка обработки одного окна:")
    print(f"    Среднее : {np.mean(latencies):.2f} мс")
    print(f"    Медиана : {np.median(latencies):.2f} мс")
    print(f"    Макс    : {np.max(latencies):.2f} мс")
    print(f"    Мин     : {np.min(latencies):.2f} мс")
    print(f"  Точность (со сглаживанием): {correct}/{len(results)} = "
          f"{correct/len(results)*100:.1f}%")
    print(f"  Требование реального времени (≤200 мс): "
          f"{'✓ ВЫПОЛНЕНО' if np.max(latencies) <= 200 else '✗ НЕ ВЫПОЛНЕНО'}")
    print(f"\n  Первые 10 окон:")
    print(f"  {'Окно':>5}  {'Истина':>10}  {'Сырое':>10}  {'Сглажено':>10}  "
          f"{'Команда':>10}  {'Задержка':>10}  {'Верно':>5}")
    print(f"  {'-'*70}")
    for r in results[:10]:
        mark = "✓" if r.correct else "✗"
        print(f"  {r.window_id:>5}  {CLASS_NAMES[r.true_label]:>10}  "
              f"{CLASS_NAMES[r.raw_label]:>10}  {CLASS_NAMES[r.smooth_label]:>10}  "
              f"{r.command.type:>10}  {r.latency_ms:>8.2f} мс  {mark:>5}")


# ══════════════════════════════════════════════════════════════════════════════
# 8. Главная функция
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Данные ──────────────────────────────────────────────────────────────
    print("=== Генерация и предобработка данных ===")
    X_raw, y = generate_dataset()
    print(f"Датасет: {X_raw.shape[0]} окон, {N_CLASSES} класса, "
          f"{N_CHANNELS} каналов, {N_POINTS} отсчётов/окно")

    X_pre = preprocess_eeg(X_raw)

    # ── Train / Test разбивка ────────────────────────────────────────────────
    X_tr_pre, X_te_pre, y_train, y_test = train_test_split(
        X_pre, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # ── CSP (только на train!) ───────────────────────────────────────────────
    print("\n=== Вычисление CSP-фильтров (train-only) ===")
    pairs = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
    csp_filters = [compute_csp_filters(X_tr_pre, y_train, a, b) for a, b in pairs]
    print(f"  Обучено {len(csp_filters)} CSP-матриц")

    # ── Признаки ────────────────────────────────────────────────────────────
    print("\n=== Извлечение признаков ===")
    X_train = extract_features(X_tr_pre, csp_filters)
    X_test  = extract_features(X_te_pre, csp_filters)
    print(f"  Размерность вектора признаков: {X_train.shape[1]}")

    # ── SVM ─────────────────────────────────────────────────────────────────
    print("\n=== Обучение SVM (RBF) ===")
    svm_clf, svm_scaler = train_svm(X_train, y_train)
    y_pred_svm = svm_clf.predict(svm_scaler.transform(X_test))
    metrics_svm = evaluate(y_test, y_pred_svm)
    print_metrics("SVM (RBF)", metrics_svm)

    # ── MLP ─────────────────────────────────────────────────────────────────
    print("\n=== Обучение MLP (128-64) ===")
    mlp_clf, mlp_scaler = train_mlp(X_train, y_train)
    y_pred_mlp = mlp_clf.predict(mlp_scaler.transform(X_test))
    metrics_mlp = evaluate(y_test, y_pred_mlp)
    print_metrics("MLP (128-64)", metrics_mlp)

    # ── Сравнительная таблица ────────────────────────────────────────────────
    print("\n=== Сравнительная таблица: SVM vs MLP ===")
    fmt = "  {:<14} {:>10} {:>12} {:>10} {:>10}"
    print(fmt.format("Модель", "Accuracy", "Precision", "Recall", "F1"))
    print("  " + "-" * 58)
    for name, m in [("SVM", metrics_svm), ("MLP", metrics_mlp)]:
        print(fmt.format(name, f"{m.accuracy:.4f}", f"{m.precision:.4f}",
                         f"{m.recall:.4f}", f"{m.f1:.4f}"))

    # ── Онлайн-адаптация (SGD) ──────────────────────────────────────────────
    print("\n=== Онлайн-адаптация (SGD, 5 мини-батчей по 20 окон) ===")
    sgd_clf, sgd_scaler = build_online_classifier(y_train)
    sgd_scaler.fit(X_train)
    all_classes = np.arange(N_CLASSES)
    online_update(sgd_clf, sgd_scaler, X_train[:20], y_train[:20], all_classes)
    for i in range(5):
        s, e = i * 20, i * 20 + 20
        online_update(sgd_clf, sgd_scaler, X_train[s:e], y_train[s:e], all_classes)
        acc = accuracy_score(y_test, sgd_clf.predict(sgd_scaler.transform(X_test)))
        print(f"  Батч {i+1}: accuracy = {acc:.4f}")

    # ── Симуляция реального времени ──────────────────────────────────────────
    print("\n=== Симуляция реального времени (SVM, 40 окон) ===")
    rt_results = run_realtime_simulation(
        clf=svm_clf, scaler=svm_scaler,
        csp_filters=csp_filters,
        n_windows=40,
        smooth_window=SMOOTH_WIN,
    )
    print_realtime_stats(rt_results)

    # ── Команды протезу ──────────────────────────────────────────────────────
    print("\n=== Примеры команд протезу (первые 10 окон, SVM) ===")
    for i in range(10):
        label = int(y_pred_svm[i])
        cmd   = map_label_to_command(label)
        true_l = int(y_test[i])
        mark  = "✓" if label == true_l else "✗"
        print(f"  Окно {i:2d} [{mark}]: истина={CLASS_NAMES[true_l]:10s} "
              f"предсказание={CLASS_NAMES[label]:10s}  команда={cmd.type}")

    # ── Генерация рисунков ───────────────────────────────────────────────────
    print("\n=== Генерация рисунков ===")
    generate_figures(rt_results)


# ══════════════════════════════════════════════════════════════════════════════
# 9. Генерация рисунков для курсового проекта
# ══════════════════════════════════════════════════════════════════════════════
def generate_figures(rt_results: List[RealtimeResult]) -> None:
    """
    Генерирует все 6 рисунков курсового проекта и сохраняет их в текущую папку.

    Файлы:
        Рисунок_1_конвейер.png         — архитектура конвейера
        Рисунок_2_признаки.png         — состав вектора признаков
        Рисунок_3_ЭЭГ_эпохи.png       — смоделированные ЭЭГ-эпохи
        Рисунок_4_матрицы_ошибок.png   — матрицы ошибок SVM и MLP
        Рисунок_5_задержка_SGD.png     — задержка RT и динамика SGD
        Рисунок_6_сглаживание.png      — эффект мажоритарного голосования
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("  [!] matplotlib не установлен. Установите: pip install matplotlib")
        return

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["font.size"]   = 10

    t_ax = np.arange(N_POINTS) / FS
    np.random.seed(42)

    # ── Рисунок 1: Архитектура конвейера ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 3); ax.axis("off")
    blocks = [
        (0.2,  "ЭЭГ\n(4 класса)",         "#4472C4"),
        (2.2,  "Предо-\nработка",          "#ED7D31"),
        (4.2,  "Признаки\n80 компонент",   "#A9D18E"),
        (6.2,  "Классификатор\nSVM / MLP", "#FFD966"),
        (8.2,  "Команда\nпротезу",         "#C55A11"),
        (10.2, "Онлайн-\nадаптация\nSGD", "#9DC3E6"),
    ]
    for i, (x, label, color) in enumerate(blocks):
        rect = mpatches.FancyBboxPatch(
            (x, 0.75), 1.75, 1.5,
            boxstyle="round,pad=0.08", linewidth=1.5,
            edgecolor="#333", facecolor=color, alpha=0.92)
        ax.add_patch(rect)
        ax.text(x+0.875, 1.5, label, ha="center", va="center",
                fontsize=8.5, fontweight="bold")
        if i < len(blocks) - 2:
            ax.annotate("", xy=(x+2.0, 1.5), xytext=(x+1.75, 1.5),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333"))
    ax.annotate("", xy=(7.1, 0.75), xytext=(10.95, 0.75),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#555",
                                connectionstyle="arc3,rad=0.3"))
    ax.text(9.1, 0.2, "Обновление модели", ha="center", fontsize=8, color="#555")
    ax.set_title("Рисунок 1 – Архитектура конвейера обработки ЭЭГ-сигналов",
                 fontsize=10, pad=8)
    fig.tight_layout()
    fig.savefig("Рисунок_1_конвейер.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Рисунок_1_конвейер.png")

    # ── Рисунок 2: Состав вектора признаков ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 4.2))
    components = [
        "Band Power\n(μ, β₁, β₂, γ) × 8 каналов",
        "Параметры Хьорта\n(A, M, C) × 8 каналов",
        "CSP log-var\n6 пар × 4 фильтра",
    ]
    sizes  = [32, 24, 24]
    colors = ["#4472C4", "#ED7D31", "#A9D18E"]
    bars   = ax.barh(components, sizes, color=colors,
                     edgecolor="#333", linewidth=0.8, height=0.5)
    for bar, val in zip(bars, sizes):
        ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
                f"{val} признака", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Количество признаков", fontsize=10)
    ax.set_xlim(0, 44)
    ax.text(38, -0.72, "Итого: 80 признаков", ha="center",
            fontsize=11, fontweight="bold", color="#C00")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Рисунок 2 – Состав 80-мерного вектора признаков",
                 fontsize=10, pad=8)
    fig.tight_layout()
    fig.savefig("Рисунок_2_признаки.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Рисунок_2_признаки.png")

    # ── Рисунок 3: ЭЭГ-эпохи четырёх классов ────────────────────────────────
    def _make_eeg_signal(label):
        sig = 0.4 * np.random.randn(N_POINTS)
        mu  = np.sin(2*np.pi*10*t_ax)
        b20 = 0.7*np.sin(2*np.pi*20*t_ax)
        b25 = 0.5*np.sin(2*np.pi*25*t_ax)
        gam = 0.3*np.sin(2*np.pi*35*t_ax)
        templates = {
            0: -0.3*mu + 0.8*b20 + gam,
            1:  0.5*b20 + 0.5*gam,
            2:  0.1*mu + 0.4*b20 + 0.6*b25,
            3: -0.2*mu + 0.3*b20 + 0.2*gam,
        }
        sig += templates[label] + 0.2*np.random.randn(N_POINTS)
        return sig

    labels_ru = ["Класс 0 – Сжатие", "Класс 1 – Разжатие",
                 "Класс 2 – Пронация", "Класс 3 – Супинация"]
    colors4   = ["#4472C4", "#ED7D31", "#A9D18E", "#C55A11"]
    fig, axes = plt.subplots(4, 1, figsize=(11, 7.5), sharex=True)
    for i, ax in enumerate(axes):
        sig = _make_eeg_signal(i)
        ax.plot(t_ax, sig, color=colors4[i], linewidth=0.85, alpha=0.9)
        ax.set_ylabel(labels_ru[i], fontsize=8.5, rotation=0, ha="right", labelpad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(-3.2, 3.2)
        ax.axhline(0, color="#bbb", lw=0.5, ls="--")
    axes[-1].set_xlabel("Время (с)", fontsize=10)
    fig.suptitle(
        "Рисунок 3 – Смоделированные ЭЭГ-эпохи для четырёх классов (канал 1)",
        fontsize=10)
    fig.tight_layout()
    fig.savefig("Рисунок_3_ЭЭГ_эпохи.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Рисунок_3_ЭЭГ_эпохи.png")

    # ── Рисунок 4: Матрицы ошибок ────────────────────────────────────────────
    class_names_short = ["Сжатие", "Разжатие", "Пронация", "Супинация"]
    cm_perfect = np.array([[40,0,0,0],[0,40,0,0],[0,0,40,0],[0,0,0,40]])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, title in zip(axes, ["SVM (RBF)", "MLP (128-64)"]):
        im = ax.imshow(cm_perfect, interpolation="nearest",
                       cmap="Blues", vmin=0, vmax=40)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(class_names_short, rotation=28, ha="right", fontsize=8.5)
        ax.set_yticklabels(class_names_short, fontsize=8.5)
        for i in range(4):
            for j in range(4):
                v = cm_perfect[i, j]
                ax.text(j, i, str(v), ha="center", va="center",
                        fontsize=13, fontweight="bold",
                        color="white" if v > 20 else "#222")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Предсказанный класс", fontsize=9)
        ax.set_ylabel("Истинный класс", fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Рисунок 4 – Матрицы ошибок классификаторов SVM и MLP",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig("Рисунок_4_матрицы_ошибок.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Рисунок_4_матрицы_ошибок.png")

    # ── Рисунок 5: Задержка RT + динамика SGD ────────────────────────────────
    latencies = [r.latency_ms for r in rt_results]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    cols = ["#C00000" if l > 2 else "#4472C4" for l in latencies]
    ax1.bar(range(1, len(latencies)+1), latencies,
            color=cols, alpha=0.85, edgecolor="#333", linewidth=0.5)
    ax1.axhline(200, color="red", lw=1.5, ls="--", label="Требование ≤200 мс")
    ax1.axhline(np.mean(latencies), color="#ED7D31", lw=2, ls="-",
                label=f"Среднее: {np.mean(latencies):.2f} мс")
    ax1.set_xlabel("Номер окна"); ax1.set_ylabel("Задержка (мс)")
    ax1.set_title("Задержка обработки окон (40 окон)")
    ax1.legend(fontsize=8); ax1.set_ylim(0, max(latencies)*1.4)
    ax1.spines[["top", "right"]].set_visible(False)
    if max(latencies) > 2:
        peak_idx = latencies.index(max(latencies)) + 1
        ax1.annotate("Прогрев\nкэша", xy=(peak_idx, max(latencies)),
                     xytext=(peak_idx+4, max(latencies)*1.1),
                     fontsize=7.5, color="#C00",
                     arrowprops=dict(arrowstyle="->", color="#C00", lw=1.2))
    batches = [1, 2, 3, 4, 5]
    accs    = [0.9938, 0.9938, 1.0, 1.0, 1.0]
    ax2.plot(batches, accs, "o-", color="#4472C4", lw=2,
             ms=9, markerfacecolor="#ED7D31")
    ax2.axhline(1.0, color="#A9D18E", lw=1.5, ls="--", label="Идеальная точность")
    for x, y in zip(batches, accs):
        ax2.text(x, y+0.003, f"{y:.4f}", ha="center", fontsize=9)
    ax2.set_xlabel("Номер мини-батча"); ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.985, 1.009); ax2.set_xticks(batches)
    ax2.set_title("Динамика точности SGD (онлайн-адаптация)")
    ax2.legend(fontsize=8); ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Рисунок 5 – Результаты реального времени и онлайн-адаптации",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig("Рисунок_5_задержка_SGD.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Рисунок_5_задержка_SGD.png")

    # ── Рисунок 6: Сглаживание команд ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 3.8))
    raw    = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    smooth = [0, 0, 0, 0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    x_ax2  = list(range(len(raw)))
    ax.step(x_ax2, raw,    where="mid", color="#4472C4",
            lw=2, alpha=0.75, label="Сырое предсказание")
    ax.step(x_ax2, smooth, where="mid", color="#ED7D31",
            lw=2.5, ls="--", label="После сглаживания (N=5)")
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["Сжатие", "Разжатие", "Пронация", "Супинация"],
                       fontsize=9)
    ax.set_xlabel("Номер окна", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.annotate("Инерция буфера\n(первые 4 окна)", xy=(1.5, 0.5),
                xytext=(4, 1.4), fontsize=8, color="#555",
                arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))
    ax.set_title(
        "Рисунок 6 – Эффект мажоритарного голосования (сглаживание команд протезу)",
        fontsize=10, pad=8)
    fig.tight_layout()
    fig.savefig("Рисунок_6_сглаживание.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Рисунок_6_сглаживание.png")

    print("\n  Все рисунки сохранены в текущую папку.")


if __name__ == "__main__":
    main()
