"""Признаки с использованием показаний только до конца указанного дня."""
import numpy as np
import pandas as pd

SIGNALS = ['temperature_2m', 'relative_humidity_2m', 'precipitation', 'rain',
           'snowfall', 'wind_speed_10m', 'surface_pressure', 'wind_speed_10m_max']
# Лаги и окна выбраны по автокорреляциям из EDA; 89 дней — максимум перед 90-дневным окном.
LAGS = [1, 2, 3, 7, 14, 30, 60, 89]
WINDOWS = [3, 7, 14, 30, 60, 90]


def calendar_features(index):
    """Календарь известен заранее; сезон: 0 зима, 1 весна, 2 лето, 3 осень."""
    idx = pd.DatetimeIndex(index)
    return pd.DataFrame(dict(hour=idx.hour, weekday=idx.dayofweek, day=idx.day,
        month=idx.month, season=(idx.month % 12)//3, year=idx.year,
        hour_sin=np.sin(2*np.pi*idx.hour/24), hour_cos=np.cos(2*np.pi*idx.hour/24),
        month_sin=np.sin(2*np.pi*(idx.month-1)/12),
        month_cos=np.cos(2*np.pi*(idx.month-1)/12)), index=idx)


def climate_normal(panel, dates, cutoff_year):
    """Норма для month-day: только предыдущие полные годы, максимум до 2023.

    cutoff_year — последний разрешённый год. 29 февраля оценивается по среднему
    норм для 28 февраля и 1 марта; календарные даты не сдвигаются после февраля.
    """
    ref = panel.loc[panel.index.year <= min(cutoff_year, 2023), 'temperature_2m']
    means = ref.groupby(ref.index.strftime('%m-%d')).mean()
    result = means.reindex(pd.DatetimeIndex(dates).strftime('%m-%d')).to_numpy(dtype=float)
    leap = pd.DatetimeIndex(dates).strftime('%m-%d') == '02-29'
    # Единое правило для всех лет, в том числе когда в ref есть 29 февраля.
    result[leap] = np.mean([means.get('02-28', np.nan), means.get('03-01', np.nan)])
    return result


def build_daily_features(panel):
    """panel — календарь одного города; текущий день уже полностью наблюдался."""
    assert panel.index.is_unique and panel.index.is_monotonic_increasing
    assert panel.index.equals(pd.date_range(panel.index.min(), panel.index.max(), freq='D'))
    pieces = [panel[SIGNALS].astype(float).add_suffix('__current')]
    for lag in LAGS:
        pieces.append(panel[SIGNALS].shift(lag).add_suffix(f'__lag_{lag}'))
    for window in WINDOWS:
        # min_periods=window: пока окно не заполнено целиком, значение остаётся NaN.
        roll = panel[SIGNALS].rolling(window, min_periods=window)
        for name in ['mean', 'std', 'min', 'max']:
            pieces.append(getattr(roll, name)().add_suffix(f'__roll_{name}_{window}'))
    temp = panel.temperature_2m
    dynamics = pd.DataFrame(index=panel.index)
    dynamics['temperature_delta_1'] = temp.diff()
    dynamics['temperature_acceleration'] = temp.diff().diff()
    pressure = panel.surface_pressure.astype(float)
    dynamics['pressure_delta_1'] = pressure.diff()
    dynamics['pressure_rate_1'] = pressure.diff()/pressure.shift(1).replace(0, np.nan)
    pieces.append(dynamics)
    cal = calendar_features(panel.index).drop(columns=['hour', 'hour_sin', 'hour_cos'])
    pieces.append(cal.add_prefix('calendar__'))
    result = pd.concat(pieces, axis=1)
    normal = pd.Series(np.nan, index=panel.index)
    for year in sorted(panel.index.year.unique()):
        dates = panel.index[panel.index.year == year]
        # Норму на год считаем только по прошлым годам, поэтому cutoff = year - 1.
        normal.loc[dates] = climate_normal(panel, dates, year-1)
    result['temperature_climate_normal'] = normal
    result['temperature_anomaly_to_normal'] = temp-normal
    return result


def aggregate_window(panel):
    """Агрегаты для классификатора: без имени города и его личной нормы."""
    out = {}
    for col in SIGNALS:
        x = panel[col].astype(float)
        for stat in ['mean', 'std', 'min', 'max']:
            out[f'{col}__{stat}'] = getattr(x, stat)()
        out[f'{col}__last'] = x.iloc[-1]
        out[f'{col}__change'] = x.iloc[-1]-x.iloc[0]
    out['temperature_amplitude'] = panel.temperature_2m.max()-panel.temperature_2m.min()
    out['wet_days'] = float(panel.precipitation.gt(0).sum()) if panel.precipitation.notna().all() else np.nan
    out['observed_precip_days'] = float(panel.precipitation.notna().sum())
    out['precip_total'] = panel.precipitation.sum(min_count=len(panel))
    out['wind_speed_max'] = panel.wind_speed_10m_max.max()  # Скорость, не порыв.
    out['temperature_delta_std'] = panel.temperature_2m.diff().std()
    return out
