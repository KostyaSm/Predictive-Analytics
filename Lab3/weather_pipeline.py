"""Единый расчёт: известный город + доступная история -> 30 дневных температур."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from feature_utils import SIGNALS, build_daily_features, climate_normal, aggregate_window
from forecast_utils import prediction_base, predict_bundle


class WeatherPipeline:
    def __init__(self, lab_root):
        self.root=Path(lab_root)
        folder=self.root/'results'/'forecast_training'
        self.config=json.loads((folder/'training_config.json').read_text(encoding="utf-8"))
        # Модели грузим по списку из конфига обучения, чтобы ключи схем не разъехались.
        self.models={key:joblib.load(folder/'fitted'/filename) for key,filename in self.config['selected_models'].items()}
        self.classifier=joblib.load(self.root/'results'/'classification_training'/'fitted'/'specialized.joblib')
        self.class_mapping=self.config['class_mapping']

    def route(self, sequences):
        """Классификация пакета окон в сохранённом порядке каналов."""
        prob=self.classifier['pipeline'].predict_proba(sequences)
        classes=self.classifier['pipeline'].classes_
        return classes[prob.argmax(axis=1)], prob.max(axis=1)

    def predict_matrices(self, X, base, current, cities, routes):
        """Пакетный прогноз по уже проверенным признакам, без доступа к целям."""
        cities=np.asarray(cities);routes=np.asarray(routes);n=len(X)
        schemes=['city','integrated','oracle_group','universal','city_learned','integrated_learned','oracle_learned']
        output={name:np.empty((n,30)) for name in schemes}
        for scheme in schemes:
            if scheme=='city':keys=np.array(['city__'+c for c in cities])
            elif scheme=='integrated':keys=np.array(['group__'+c for c in routes])
            elif scheme=='oracle_group':keys=np.array(['group__'+self.class_mapping[c] for c in cities])
            elif scheme=='city_learned':keys=np.array(['city_learned__'+c for c in cities])
            elif scheme=='integrated_learned':keys=np.array(['group_learned__'+c for c in routes])
            elif scheme=='oracle_learned':keys=np.array(['group_learned__'+self.class_mapping[c] for c in cities])
            else:keys=np.repeat('universal__all',n)
            for key in np.unique(keys):
                index=np.flatnonzero(keys==key)
                output[scheme][index]=predict_bundle(self.models[key],X.iloc[index],base[index],current[index])
        # Две простые схемы для сравнения: норма дня и последнее известное значение.
        output['seasonal_normal']=np.asarray(base).copy()
        output['persistence']=np.repeat(np.asarray(current)[:,None],30,axis=1)
        return output

    def predict(self, city, origin, history):
        """history — дневная таблица с city/date; используются только даты <= origin.

        Для точного совпадения нормы требуется история города с 2019-01-01.
        Название города известно, но не передаётся классификатору как признак.
        Сохранённые веса разрешено применять с конца 2023 года.
        """
        if city not in self.class_mapping:raise ValueError('Город отсутствует в обученном наборе.')
        origin=pd.Timestamp(origin)
        if origin!=origin.normalize():raise ValueError('origin должен обозначать календарный день без времени.')
        if origin<pd.Timestamp('2023-12-31'):raise ValueError('Модель ещё не была обучена к указанной дате.')
        part=history.loc[history.city.eq(city)&history.date.le(origin)].copy().set_index('date').sort_index()
        if part.index.has_duplicates:raise ValueError('Повторяющиеся дневные даты.')
        if part.empty or part.index.min()!=pd.Timestamp('2019-01-01') or part.index.max()!=origin:
            raise ValueError('Нужна история с 2019-01-01 по origin для согласованной нормы.')
        part=part.asfreq('D')
        if len(part)<90 or not np.isfinite(part[SIGNALS].iloc[-90:].to_numpy()).all():
            raise ValueError('Недостаточно полных наблюдений в последних 90 днях.')
        X=build_daily_features(part).loc[[origin]]
        dates=pd.date_range(origin+pd.Timedelta(days=1),periods=30,freq='D')
        current=np.array([part.loc[origin,'temperature_2m']])
        base=prediction_base(climate_normal(part,dates,origin.year-1)[None,:],current)
        length=self.classifier['window_days']
        # Окно для классификатора: последние length дней в порядке каналов SIGNALS.
        sequence=part[SIGNALS].iloc[-length:].to_numpy(dtype=np.float32).T[None,:,:]
        route,confidence=self.route(sequence)
        predictions=self.predict_matrices(X,base,current,[city],route)
        result=pd.DataFrame({'date':dates,'city_name':city,'origin':origin,'predicted_class':route[0],'class_confidence':confidence[0]})
        for scheme,values in predictions.items():result[scheme]=values[0]
        return result
