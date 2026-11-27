# CPG Dog Walking Control

Управление Unitree Go2 в Isaac Sim: обучаемая политика PPO, фазовый CPG или спайковый CPG на нейронах Ижикевича, позные коррекции и независимые шаги h/g.

Проект основан на [visual_postural_cpgrl](https://github.com/titoirfan/visual_postural_cpgrl), commit `f34b3a370544f125af9c449b6c838f904c2e4686`. Сохранены [MIT-лицензия](LICENSE), [авторский README](docs/UPSTREAM_README.md) и [сведения о происхождении и изменениях](PROVENANCE.json).

## Статус

Исследовательский прототип. В окружении пользователя пройдена инициализация Kit и создание среды; обучение остановилось при сбросе датчика. Текущая версия содержит исправления порядка запуска Kit и обмена памятью Warp/PyTorch. После последнего исправления успешное обучение и сохранение рыси на Go2 ещё не подтверждены. Обученных весов в репозитории нет.

Локально прошли **65 CPU-тестов**, включая реальные массивы Warp 1.13.0, частичные сбросы сред, кинематику, независимые часы CPG и оценку синтетической рыси. [Отчёт](validation/local_tests.json). Испытания с механикой Isaac Sim и CUDA этими тестами не заменяются.

## Схема управления

```mermaid
flowchart TD
  A[Задание скорости и датчики] --> B[Политика PPO]
  B --> C[CPG: фазы или 8 нейронов Ижикевича]
  C --> D[Траектории четырёх стоп]
  D --> E[Обратная кинематика]
  B --> F[Позные коррекции]
  E --> G[12 целевых углов суставов]
  F --> G
  G --> H[Приводы Go2]
  H --> A
```

В спайковом CPG четыре модуля по два нейрона. Доступны цепь, кольцо, звезда и полный граф; есть несвязанный контроль. Политика меняет размах движений и возбуждение генераторов, а также задаёт сглаженные поправки позы. Связи и начальные условия CPG настроены на рысь.

## Запуск на подготовленной Ubuntu

Используется существующая установка пользователя: Python 3.12, Isaac Sim 6.0.0.1, Isaac Lab 6.1.11 из `/home/guba_av/IsaacLab3`, PyTorch 2.11.0+cu128, RSL-RL 5.0.1. Версию RSL-RL для другой установки нужно брать из её штатного train.py; подробности — в [инструкции](README_RU.md).

```bash
conda activate /home/guba_av/.conda/envs/isaacsim6_gui
cd /home/guba_av/IsaacLab/Archive_from_PC
git clone https://github.com/artemguba/cpg_dog_walking_control.git
cd cpg_dog_walking_control

export CPG_PYTHON=/home/guba_av/.conda/envs/isaacsim6_gui/bin/python
export ISAACLAB_ROOT=/home/guba_av/IsaacLab3

bash run_ubuntu.sh check-env
bash scripts/train_go2_probe.sh
```

Проверочный запуск: 8 сред, 2 итерации, h=0,05 мс, g=0,1 мс. Скрипт выводит полный путь к журналу `results/train_probe_sensorfix_*.log`. В журнале ожидаются `KIT_READY_BEFORE_TASK_CONFIG` перед загрузкой конфигурации и затем `Learning iteration`.

Основное обучение после успешной проверки:

```bash
bash scripts/train_go2_probe.sh --num_envs 256 --max_iterations 1000 --run_name full_seed1
```

Это новое обучение; продолжение с checkpoint задаётся отдельно параметрами RSL-RL.

## Эксперименты h/g

- h — шаг численного интегрирования нейронов.
- g — период доставки накопленных спайков по синапсам CPG.
- В профиле `article` физика и суставные цели обновляются через 5 мс, политика — через 20 мс.
- Серия h меняет h при g=1,6 мс; серия g меняет g при h=0,05 мс. Выполняются дополнительные прогоны для проверки сходимости контрольных значений.

```bash
bash run_ubuntu.sh sweep-go2 --plan
bash run_ubuntu.sh sweep-go2 \
  --checkpoint /absolute/path/to/model.pt \
  --backend izh --topology full --gain 0.1 \
  --clock-profile article --num-envs 32 --seed 1 \
  --output results/go2_izh_full_seed1 \
  -- env.enable_reflex_network=true env.enable_exteroception=false
```

Использовать веса, обученные с теми же основными часами и настройками наблюдений. Оценка доступности фазы CPG сама по себе не доказывает сохранение рыси. Методика, критерии и ограничения — в [README_RU.md](README_RU.md).

## Тесты и материалы

```bash
"$CPG_PYTHON" -m unittest discover -s tests -v
```

CPU-тесты численного ядра требуют PyTorch и NumPy; три проверки с настоящими массивами Warp выполняются при доступном `warp-lang`. Полный запуск обучения требует подготовленной среды Isaac Lab.

- [Код генератора](modules/multiclock_cpg.py), [нейроны Ижикевича](modules/izh_neurons.py), [планировщик h/g](modules/neural_clock.py).
- [Адаптер Isaac Lab](exts/cpg/cpg/tasks/cpg/cpg_multiclock_env.py), [совместимость Warp/Torch](modules/lab_compat.py).
- [Документы, схемы и черновик статьи](docs/README.md).
