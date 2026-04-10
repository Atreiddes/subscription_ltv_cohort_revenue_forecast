# Revenue Forecast

Прогноз 240-дневного revenue для когорт 1-15 июля 2025 (subscription mobile app, weekly sub $7.99).

## Запуск

```
python cohort_model.py
```

Создаёт: `forecast_A_daily_revenue.csv`, `forecast_B_daily_revenue_by_country.csv`, `report_data.json`, обновляет `report.html`.

## Подход

Daily RPUD (revenue per user per day) кривая + sBG survival + BdW tail + country/source стратификация.

Тренировка на данных до 1 июля, прогноз для когорт 1-15 июля.

## Коррекции

- CV correction: weighted average последних 2 фолдов (May, June)
- Trend correction: экстраполяция day-0 RPUD (линейно по Apr/May/Jun)
- Conv rate correction: экстраполяция W0 conversion (6 месяцев)

Все коррекции используют только pre-July данные, для исключения data leak.

## Результаты

MAPE 1.7%, bias -1.2% на out-of-sample тесте (1-15 июля).
CV: March 16.2%, April 14.3%, May 10.0%, June 5.9%.

Total forecast: $41 004 для 15 когорт (1 956 юзеров).

## Файлы

- `cohort_model.py` - основная модель
- `compare_methods.py` - сравнение альтернативных подходов
- `forecast_A_daily_revenue.csv` - прогноз по дням
- `forecast_B_daily_revenue_by_country.csv` - прогноз по странам
- `report.html` - отчёт с графиками (Plotly)
- `report_data.json` - данные для отчёта
