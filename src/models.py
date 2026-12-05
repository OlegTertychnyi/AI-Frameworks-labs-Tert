"""Реализует KNN, линейные модели, CART, случайный лес и бустинг."""

import heapq
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

BINS = 32


def sigmoid(score):
    """Преобразует логиты в вероятности с устойчивым вычислением экспоненты."""
    return np.exp(-np.logaddexp(0.0, -score))


def neighbor_average(targets, distances, weights):
    """Усредняет ответы соседей равномерно или с весами, обратными расстояниям."""
    if weights == "uniform":
        return targets.mean(axis=1)
    zero = distances == 0
    inverse = np.divide(1, distances, out=np.zeros_like(distances), where=~zero)
    inverse[zero.any(axis=1)] = zero[zero.any(axis=1)]
    return np.sum(inverse * targets, axis=1) / inverse.sum(axis=1)


@njit(cache=True, nogil=True)
def nearest_in_block(distances, k):
    """Находит k ближайших соседей в каждой строке матрицы расстояний."""
    values = np.empty((len(distances), k), np.float32)
    indices = np.empty((len(distances), k), np.int32)
    for i, row in enumerate(distances):
        heap = [(-np.float32(np.inf), -1)]
        for _ in range(k - 1):
            heap.append((-np.float32(np.inf), -1))
        for j, distance in enumerate(row):
            if distance < -heap[0][0]:
                heapq.heapreplace(heap, (-distance, -j))
        for pos in range(k - 1, -1, -1):
            distance, j = heapq.heappop(heap)
            values[i, pos] = -distance
            indices[i, pos] = -j
    return values, indices


class KNN:
    """Прогнозирует ответ по ближайшим соседям для классификации и регрессии."""

    def __init__(self, k=5, weights="uniform", jobs=6):
        """Сохраняет число соседей, правило взвешивания и число потоков."""
        self.k = k
        self.weights = weights
        self.jobs = jobs

    def fit(self, x, y):
        """Сохраняет обучающие признаки, ответы и квадраты норм объектов."""
        self.x = np.ascontiguousarray(x, dtype=np.float32)
        self.y = np.asarray(y)
        self.norms = np.einsum("ij,ij->i", self.x, self.x)
        return self

    def neighbors(self, x):
        """Возвращает евклидовы расстояния и индексы ближайших обучающих объектов."""
        x = np.ascontiguousarray(x, dtype=np.float32)

        def one_batch(start):
            """Ищет соседей для блока запросов и уточняет расстояния до них."""
            query = x[start : start + 48]
            squared = query @ self.x.T
            squared *= -2
            squared += self.norms
            squared += np.einsum("ij,ij->i", query, query)[:, None]
            np.maximum(squared, 0, out=squared)
            values, indices = nearest_in_block(squared, self.k)
            delta = query[:, None, :] - self.x[indices]
            exact = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
            order = np.argsort(exact, axis=1, kind="stable")
            return np.take_along_axis(exact, order, axis=1), np.take_along_axis(
                indices, order, axis=1
            )

        starts = range(0, len(x), 48)
        with (
            threadpool_limits(limits=1, user_api="blas"),
            ThreadPoolExecutor(self.jobs) as pool,
        ):
            batches = list(pool.map(one_batch, starts))
        distances, indices = zip(*batches)
        return np.concatenate(distances), np.concatenate(indices)

    def predict(self, x):
        """Возвращает вероятность класса 1 или взвешенный прогноз регрессии."""
        distances, indices = self.neighbors(x)
        return neighbor_average(self.y[indices], distances, self.weights)


class Linear:
    """Обучает линейную регрессию, Ridge или бинарную логистическую регрессию.

    Логистическая модель использует шаг Ньютона с подбором длины шага.
    """

    def __init__(self, classification=False, alpha=0.0, c=1.0):
        """Сохраняет тип задачи и коэффициенты регуляризации."""
        self.classification = classification
        self.alpha = alpha
        self.c = c

    def fit(self, x, y):
        """Оценивает коэффициенты и свободный член линейной или логистической модели."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.x_center = x.mean(axis=0)
        x = x - self.x_center
        if not self.classification:
            self.intercept = y.mean()
            centered_y = y - self.intercept
            if self.alpha:
                gram = x.T @ x
                gram.flat[:: len(gram) + 1] += self.alpha
                self.weights = np.linalg.solve(gram, x.T @ centered_y)
            else:
                self.weights = np.linalg.lstsq(x, centered_y, rcond=None)[0]
            return self

        design = np.column_stack((np.ones(len(x)), x))
        parameters = np.zeros(design.shape[1])
        penalty = np.full(design.shape[1], 1.0 / (len(y) * self.c))
        penalty[0] = 0

        def loss(score, coefficients):
            """Вычисляет среднюю логистическую потерю и L2-штраф на коэффициенты."""
            log_loss = np.mean(np.logaddexp(0, score) - y * score)
            return log_loss + 0.5 * np.dot(penalty, coefficients**2)

        score = design @ parameters
        for _ in range(50):
            probability = sigmoid(score)
            gradient = design.T @ (probability - y) / len(y) + penalty * parameters
            if np.linalg.norm(gradient, ord=np.inf) < 1e-8:
                break
            variance = probability * (1 - probability)
            hessian = design.T @ (design * variance[:, None]) / len(y)
            hessian.flat[:: len(hessian) + 1] += penalty
            direction = np.linalg.solve(hessian, gradient)
            score_direction = design @ direction
            current = loss(score, parameters)
            slope = gradient @ direction

            step = 1.0
            for _ in range(30):
                trial = parameters - step * direction
                trial_score = score - step * score_direction
                if loss(trial_score, trial) <= current - 1e-4 * step * slope:
                    parameters, score = trial, trial_score
                    break
                step *= 0.5
            else:
                raise RuntimeError("Не удалось подобрать шаг логистической регрессии.")
        else:
            raise RuntimeError("Логистическая регрессия не сошлась.")
        self.intercept, self.weights = parameters[0], parameters[1:]
        return self

    def predict(self, x):
        """Вычисляет линейный прогноз или вероятность положительного класса."""
        score = (x - self.x_center) @ self.weights + self.intercept
        return sigmoid(score) if self.classification else score


@njit(cache=True, nogil=True)
def best_split(x, rows, y, weights, dimensions, width, min_leaf):
    """Перебирает пороги в дискретных признаках и выбирает разбиение с наименьшей ошибкой."""
    best_feature, best_cut, best_loss = -1, -1, np.inf
    for position, feature in enumerate(dimensions):
        if position >= width and best_feature >= 0:
            break
        count = np.zeros(BINS, np.int64)
        mass = np.zeros(BINS, np.float64)
        target = np.zeros(BINS, np.float64)
        for row in rows:
            bucket = x[row, feature]
            count[bucket] += 1
            mass[bucket] += weights[row]
            target[bucket] += weights[row] * y[row]
        total_mass, total_target = mass.sum(), target.sum()
        left_count, left_mass, left_target = 0, 0.0, 0.0
        for cut in range(BINS - 1):
            if count[cut] == 0:
                continue
            left_count += count[cut]
            left_mass += mass[cut]
            left_target += target[cut]
            if left_count < min_leaf or len(rows) - left_count < min_leaf:
                continue
            right_mass, right_target = (
                total_mass - left_mass,
                total_target - left_target,
            )
            if left_mass <= 0 or right_mass <= 0:
                continue
            loss = -(left_target**2 / left_mass + right_target**2 / right_mass)
            if loss < best_loss - 1e-10:
                best_feature, best_cut, best_loss = feature, cut, loss
    return best_feature, best_cut, best_loss


@njit(cache=True, nogil=True)
def traverse(x, feature, cut, left, right):
    """Проводит объекты от корня до листа и возвращает индексы листьев."""
    leaves = np.empty(len(x), np.int32)
    for i in range(len(x)):
        node = 0
        while feature[node] >= 0:
            node = left[node] if x[i, feature[node]] <= cut[node] else right[node]
        leaves[i] = node
    return leaves


@dataclass
class Node:
    """Хранит прогноз узла, условие разбиения и индексы дочерних узлов."""

    value: float
    feature: int = -1
    cut: int = -1
    left: int = -1
    right: int = -1


class CART:
    """Строит дерево решений по дискретизированным признакам."""

    def __init__(self, depth, min_leaf, feature_share=1.0, seed=42):
        """Сохраняет ограничения глубины, размера листа и доли признаков в узле."""
        self.depth = depth
        self.min_leaf = min_leaf
        self.feature_share = feature_share
        self.seed = seed

    def fit(self, x, y, weights=None, rows=None):
        """Строит дерево на заданных строках с учётом весов наблюдений."""
        weights = np.ones(len(y)) if weights is None else weights
        rows = np.arange(len(y)) if rows is None else rows
        rng = np.random.default_rng(self.seed)
        width = max(1, int(x.shape[1] * self.feature_share))
        self.nodes = []

        def grow(rows, depth):
            """Создаёт узел и рекурсивно строит его потомков при наличии полезного разбиения."""
            values, mass = y[rows], weights[rows]
            average = np.average(values, weights=mass)
            idx = len(self.nodes)
            node = Node(average)
            self.nodes.append(node)
            if (
                depth == self.depth
                or len(rows) < 2 * self.min_leaf
                or np.ptp(values) == 0
            ):
                return idx
            dimensions = rng.permutation(x.shape[1])
            feature, cut, loss = best_split(
                x, rows, y, weights, dimensions, width, self.min_leaf
            )
            if feature < 0 or loss >= -(average**2 * mass.sum()) - 1e-9:
                return idx
            take_left = x[rows, feature] <= cut
            node.feature, node.cut = feature, cut
            node.left = grow(rows[take_left], depth + 1)
            node.right = grow(rows[~take_left], depth + 1)
            return idx

        grow(rows, 0)
        return self

    def leaves(self, x):
        """Возвращает индекс листа для каждого объекта."""
        parameters = np.array(
            [(n.feature, n.cut, n.left, n.right) for n in self.nodes], dtype=np.int32
        ).T.copy()
        return traverse(x, *parameters)

    def predict(self, x):
        """Возвращает сохранённый прогноз листа для каждого объекта."""
        return np.array([node.value for node in self.nodes])[self.leaves(x)]


class Forest:
    """Обучает ансамбль деревьев на бутстрэп-выборках со случайным выбором признаков."""

    def __init__(self, n, depth, min_leaf, feature_share, seed=42, jobs=6):
        """Сохраняет параметры ансамбля, отдельных деревьев и параллельного запуска."""
        self.n, self.depth, self.min_leaf = n, depth, min_leaf
        self.feature_share, self.seed, self.jobs = feature_share, seed, jobs

    def fit(self, x, y):
        """Строит деревья независимо на бутстрэп-выборках обучающих строк."""
        seeds = np.random.default_rng(self.seed).integers(0, 2**31 - 1, size=self.n)

        def train_tree(seed):
            """Выбирает строки с возвращением и обучает одно дерево."""
            rng = np.random.default_rng(seed)
            draw = rng.integers(0, len(y), size=len(y))
            tree = CART(self.depth, self.min_leaf, self.feature_share, seed)
            return tree.fit(x, y, rows=draw)

        with ThreadPoolExecutor(self.jobs) as pool:
            self.trees = list(pool.map(train_tree, seeds))
        return self

    def predict(self, x):
        """Усредняет прогнозы всех деревьев леса."""
        return np.mean([tree.predict(x) for tree in self.trees], axis=0)


class Boosting:
    """Строит последовательный ансамбль деревьев для классификации и регрессии."""

    def __init__(self, n, depth, min_leaf, rate, subsample, classification, seed=42):
        """Сохраняет параметры деревьев, шага обучения, подвыборки и типа задачи."""
        self.n, self.depth, self.min_leaf = n, depth, min_leaf
        self.rate, self.subsample = rate, subsample
        self.classification, self.seed = classification, seed

    def fit(self, x, y):
        """Обучает деревья на псевдоостатках и последовательно уточняет прогноз."""
        rng = np.random.default_rng(self.seed)
        self.initial = float(y.mean())
        if self.classification:
            probability = np.clip(self.initial, 1e-12, 1 - 1e-12)
            self.initial = np.log(probability / (1 - probability))
        score = np.full(len(y), self.initial)
        self.trees = []
        all_rows = np.arange(len(y))
        for _ in range(self.n):
            prediction = sigmoid(score) if self.classification else score
            residual = y - prediction
            rows = (
                all_rows
                if self.subsample == 1
                else np.sort(
                    rng.choice(len(y), size=int(self.subsample * len(y)), replace=False)
                )
            )
            tree = CART(self.depth, self.min_leaf, seed=rng.integers(0, 2**31 - 1))
            tree.fit(x, residual, rows=rows)
            if self.classification:
                leaves = tree.leaves(x[rows])
                size = len(tree.nodes)
                numerator = np.bincount(leaves, weights=residual[rows], minlength=size)
                curvature = prediction[rows] * (1 - prediction[rows])
                denominator = np.bincount(leaves, weights=curvature, minlength=size)
                updates = np.divide(
                    numerator,
                    denominator,
                    out=np.zeros(size),
                    where=denominator > 1e-12,
                )
                for idx, node in enumerate(tree.nodes):
                    if node.feature < 0:
                        node.value = updates[idx]
            score += self.rate * tree.predict(x)
            self.trees.append(tree)
        return self

    def predict(self, x):
        """Суммирует поправки деревьев и применяет сигмоиду для классификации."""
        score = np.full(len(x), self.initial)
        for tree in self.trees:
            score += self.rate * tree.predict(x)
        return sigmoid(score) if self.classification else score
