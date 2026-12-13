# Лабораторная № 4. Приближение функций

[Отчёт](function_approximation_methods.ipynb) · [Код](approximation.py)

Задача VI.9.29: по населению США за 1910–2000 годы спрогнозировать 2010 год
и сравнить с 308 745 538 человек из условия.

Методы: полином Ньютона степени 9, натуральный кубический сплайн с собственной
прогонкой и МНК степени 2. Сплайн продолжается за сетку последним кубическим
полиномом. На этих данных наименьшая ошибка у МНК — около 1.21%.

Из корня репозитория:

```powershell
python -m pip install -r function_approximation_methods/requirements.txt
python function_approximation_methods/approximation.py
python -m unittest discover -s function_approximation_methods -v
```

Для отчёта откройте `.ipynb` в VS Code, выберите ядро Python и нажмите **Run All**.
В нём сохранены таблица сравнения и график.
