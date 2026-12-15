# Выводы по пункту 2.5

- city / Москва: SeasonalNormal, вход базовый, validation MAE 3.402 °C.
- city / Санкт-Петербург: SeasonalNormal, вход базовый, validation MAE 3.454 °C.
- city / Сочи: SeasonalNormal, вход базовый, validation MAE 2.469 °C.
- city / Геленджик: SeasonalNormal, вход базовый, validation MAE 3.132 °C.
- city / Благовещенск: SeasonalNormal, вход базовый, validation MAE 2.575 °C.
- city / Находка: SeasonalNormal, вход базовый, validation MAE 2.284 °C.
- group / class_0: SeasonalNormal, вход базовый, validation MAE 2.929 °C.
- group / class_1: SeasonalNormal, вход базовый, validation MAE 2.801 °C.
- universal / all: Ridge, вход 30.0, validation MAE 2.884 °C.

Обучены отдельные городские, групповые и универсальная модели с прямым выходом 1–30 дней. Выбор выполнен на 2024; тестовые метрики не рассчитывались. Сериализация и форма выходов проверены. Дальше — оценка фиксированных прогнозов и интеграция.

Дополнительно сохранены лучшие обучаемые модели городов/групп (Ridge/RandomForest), выбранные по той же validation-таблице. Они предназначены для отдельного сравнения маршрутизации, без изменения основного выбора с базовыми моделями.
