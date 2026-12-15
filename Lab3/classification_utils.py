"""Интервальный подход для многомерных временных рядов.

Собственная реализация преобразования random intervals; это не точная
реализация Time Series Forest из статьи. Преобразование с общими интервалами
используется перед RandomForestClassifier, как в RandomIntervalClassifier.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class RandomIntervalFeatures(TransformerMixin, BaseEstimator):
    """Mean, std и линейный наклон каждого канала на случайных интервалах.

    Ожидается форма (примеры, каналы, дни). Интервалы определяются только при
    fit и затем фиксируются. Абсолютный уровень температуры сохраняется.
    """
    def __init__(self, n_intervals=16, min_length=3, random_state=42):
        self.n_intervals = n_intervals
        self.min_length = min_length
        self.random_state = random_state

    @staticmethod
    def _array(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 3 or not np.isfinite(X).all():
            raise ValueError('Нужны конечные числа формы (примеры, каналы, дни).')
        if not X.shape[0]:
            raise ValueError('Пустая выборка.')
        return X

    def fit(self, X, y=None):
        X = self._array(X)
        self.n_channels_, self.n_timepoints_ = X.shape[1:]
        if not isinstance(self.n_intervals, int) or self.n_intervals < 1:
            raise ValueError('n_intervals должен быть положительным целым.')
        if not 3 <= self.min_length <= self.n_timepoints_:
            raise ValueError('Недопустимая минимальная длина интервала.')
        rng = np.random.default_rng(self.random_state)
        intervals = [(0, self.n_timepoints_)]  # Полное окно обязательно.
        for _ in range(self.n_intervals):
            length = int(rng.integers(self.min_length, self.n_timepoints_+1))
            start = int(rng.integers(0, self.n_timepoints_-length+1))
            intervals.append((start, start+length))
        self.intervals_ = np.array(intervals, dtype=int)
        return self

    def transform(self, X):
        check_is_fitted(self, 'intervals_')
        X = self._array(X)
        if X.shape[1:] != (self.n_channels_, self.n_timepoints_):
            raise ValueError('Каналы или длина окна отличаются от обучающих.')
        features = []
        for start, end in self.intervals_:
            segment = X[:, :, start:end]
            t = np.arange(end-start, dtype=float)
            t -= t.mean()
            mean = segment.mean(axis=2)
            # Коэффициент наклона МНК: изменение показателя за один день.
            slope = ((segment-mean[:, :, None])*t).sum(axis=2)/(t*t).sum()
            features.extend([mean, segment.std(axis=2), slope])
        return np.concatenate(features, axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'intervals_')
        return np.array([f'interval_{i}_{start}_{end}__{stat}__channel_{ch}'
            for i, (start, end) in enumerate(self.intervals_)
            for stat in ['mean', 'std', 'slope'] for ch in range(self.n_channels_)])
