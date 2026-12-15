"""Общие функции многогоризонтного прогноза и его оценки."""
import numpy as np
import pandas as pd


def prediction_base(future_normal, current):
    """В первом году норма неизвестна: резерв — последнее известное значение."""
    normal = np.asarray(future_normal, dtype=float)
    return np.where(np.isfinite(normal), normal, np.asarray(current)[:, None])


def predict_bundle(bundle, X, base, current):
    """Все fitted-преобразователи уже находятся внутри сохранённого pipeline."""
    if bundle['family'] == 'Persistence':
        return np.repeat(np.asarray(current)[:, None], base.shape[1], axis=1)
    if bundle['family'] == 'SeasonalNormal':
        return np.asarray(base).copy()
    # Обучаемые семейства предсказывают поправку к базе, а не температуру целиком.
    return np.asarray(base) + bundle['pipeline'].predict(X[bundle['columns']])


def forecast_metrics(y, pred, current):
    """Метрики в °C; процентные метрики явно учитывают нулевые знаменатели."""
    y=np.asarray(y,dtype=float); pred=np.asarray(pred,dtype=float)
    error=pred-y; denominator=np.abs(y)
    mask=denominator>1e-8
    total=denominator.sum()
    actual_delta=y-np.asarray(current)
    predicted_delta=pred-np.asarray(current)
    # Нейтральная зона 0.1°C соответствует округлению исходного набора.
    sign=lambda x:np.where(x>.1,1,np.where(x<-.1,-1,0))
    return dict(n=y.size,MAE=np.abs(error).mean(),RMSE=np.sqrt((error**2).mean()),
        MAPE=100*np.mean(np.abs(error)[mask]/denominator[mask]) if mask.any() else np.nan,
        WAPE=100*np.abs(error).sum()/total if total>1e-8 else np.nan,
        mape_used=int(mask.sum()),mape_excluded=int((~mask).sum()),
        direction_accuracy=np.mean(sign(actual_delta)==sign(predicted_delta)))
