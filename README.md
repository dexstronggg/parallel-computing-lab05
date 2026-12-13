# Лабораторная работа № 5

## Операции с группами процессов и коммуникаторами. Двумерная декомпозиция матрицы

[Отчёт с результатами, графиками и ответами на вопросы](report.md)

| Параметр | Значение |
|---|---|
| Дисциплина | Параллельные вычисления |
| Студент | Юрьев Илья |
| Группа | ПИН-м-о-26-1 |
| Среда измерений | Windows 11 Pro · Python 3.12.4 · Intel MPI 2021.19.2 |

## Структура проекта

| Путь | Содержимое |
|---|---|
| [data](data) | Контрольная матрица и вектор |
| [src/grid.py](src/grid.py) | Сетка процессов, распределение блоков и умножение |
| [src/cg.py](src/cg.py) | Метод сопряжённых градиентов с двумерным разбиением |
| [src/demo.py](src/demo.py) | Чтение файлов и решение контрольной задачи |
| [src/check.py](src/check.py) | Сравнение с NumPy |
| [reference](reference) | Версии 3-1 и 3-2 из предыдущих работ |
| [src/measure.py](src/measure.py) | Генерация данных и измерение времени |
| [src/analyze.py](src/analyze.py) | Расчёт показателей и построение графиков |
| [report](report) | Первичные замеры, сводная таблица и графики |

## Подготовка

Команды выполняются в PowerShell из корня проекта. Для Intel MPI лучше использовать путь к окружению без кириллицы. Если окружение уже создано, достаточно указать его путь в `$venv` и настроить переменные среды.

```powershell
$venv = "$env:LOCALAPPDATA\mpi-lab05"
py -3.12 -m venv $venv
& "$venv\Scripts\python.exe" -m pip install -r requirements.txt
$env:Path = "$venv\Scripts;$venv\Library\bin;$env:Path"
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:I_MPI_FABRICS = 'shm'
$env:I_MPI_PIN = '0'
$env:I_MPI_WAIT_MODE = '1'
```

## Контрольный пример

```powershell
mpiexec -n 4 python -m src.demo data
```

В `in.dat` записаны сначала число строк M, затем число столбцов N. В `AData.dat` записана матрица по строкам, в `xData.dat` — N элементов вектора. Числа разделены пробелами или переводами строк.

Программа записывает произведение в `Results_parallel.dat`, затем по этому произведению восстанавливает решение и сохраняет его в `Results_cg.dat`. Для контрольной матрицы ожидаются соответственно `[9, 21, 36, 4, -6]` и `[2, -1, 3]`. Однозначное восстановление исходного вектора возможно при линейно независимых столбцах.

## Проверка и измерения

```powershell
foreach ($p in 1,4,9,16) {
    mpiexec -n $p python -m mpi4py -m src.check
    if ($LASTEXITCODE) { throw "Ошибка проверки p=$p" }
}
```

Для построения графиков по сохранённым CSV достаточно выполнить `python -m src.analyze`. Следующие команды заново измеряют время и перезаписывают файлы в `report`.

```powershell
foreach ($p in 1,4,9,16) {
    mpiexec -n $p python -m src.measure
    if ($LASTEXITCODE) { throw "Ошибка измерения p=$p" }
}
python -m src.analyze
```

[Таблица в Markdown](report/table.md) и [сводная таблица CSV](report/metrics.csv) создаются автоматически. В основном отчёте приведены результаты исходной серии.
