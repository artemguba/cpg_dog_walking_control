# CPG Dog Walking Control

Управление Unitree Go2 в Isaac Sim: обучаемая политика PPO, фазовый CPG или спайковый CPG на нейронах Ижикевича, позные коррекции и независимые шаги h/g.

Проект основан на [visual_postural_cpgrl](https://github.com/titoirfan/visual_postural_cpgrl), commit `f34b3a370544f125af9c449b6c838f904c2e4686`. Сохранены [MIT-лицензия](LICENSE) и [сведения о происхождении кода](PROVENANCE.json).

## Статус

Исследовательский прототип. По журналу пользователя от 09.12.2026 завершены 1000 итераций PPO в 256 средах: 12 288 000 переходов за 97 338,81 с; обе записи и монтаж выполнены. Пользователь сообщает о неподвижных лапах в итоговом ролике. Успешная ходьба и устойчивая рысь не подтверждены. Обученных весов в репозитории нет.

Локально проверяются численное ядро, реальные CPU-массивы Warp 1.13.0, первый и частичный reset, кинематика, независимые часы, сохранение начальной политики и сборка настоящего MP4 из явно обозначенных тестовых кадров. Испытания с механикой Isaac Sim и CUDA этими тестами не заменяются.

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

## Обучение и ролик «до/после»

Из уже клонированного проекта:

```bash
git pull --ff-only
/home/guba_av/.conda/envs/isaacsim6_gui/bin/python -m pip install -r requirements-video.txt
bash scripts/train_go2_showcase.sh --output results/advisor_seed1
```

Сначала проверяются MP4, кириллический шрифт и настоящая камера Go2. Затем запускается новое обучение: 256 сред, 1000 итераций, seed=1, прежний CPG с h=0,05 мс и g=0,1 мс. По прежнему замеру обучение займёт около 27 часов; две записи — ещё десятки минут. Успех обучения ходьбе этим бюджетом не гарантируется.

Результат: `results/advisor_seed1/go2_cpg_before_after.mp4`, 1920×1080, 25 кадров/с, 12 с модельного времени. Слева и справа — реальный Go2, счётчики спайков восьми нейронов в интервалах 20 мс, контакты лап, скорость и сбросы. Начальные веса сохраняются перед первым действием PPO; `model_0.pt` уже содержит первое обновление и не используется как «до». Подробности, фоновый запуск и повтор записи — в [README_RU.md](README_RU.md#обучение-и-видео-допосле).

## Эксперименты h/g

Если Go2 стоит, сначала проанализировать существующую запись без Isaac и переобучения:

```bash
"$CPG_PYTHON" scripts/diagnose_go2_showcase.py --job results/advisor_seed1_headless
```

Отчёт показывает скорость, доступность четырёх фаз, спайки и смены опор; старый формат не содержит действий политики и состояния защитной стойки. См. [диагностику](README_RU.md#если-собака-стоит).

Для короткого парного теста исходной policy и фиксированного возбуждения I=5 на тех же весах:

```bash
"$CPG_PYTHON" -u scripts/run_go2_drive_probe.py --job results/advisor_seed1_headless --seconds 2 --current 5
```

Тест сохраняет отдельные диагностические результаты; h/g и нейронные уравнения прежние. Возобновление спайков ещё не доказывает ходьбу. Подробности — в [парной проверке](README_RU.md#парная-проверка-возбуждения-на-сохранённых-весах).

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

## Тесты

```bash
"$CPG_PYTHON" -m unittest discover -s tests -v
```

CPU-тесты численного ядра требуют PyTorch и NumPy; три проверки с настоящими массивами Warp выполняются при доступном `warp-lang`. Полный запуск обучения требует подготовленной среды Isaac Lab.

- [Код генератора](modules/multiclock_cpg.py), [нейроны Ижикевича](modules/izh_neurons.py), [планировщик h/g](modules/neural_clock.py).
- [Адаптер Isaac Lab](exts/cpg/cpg/tasks/cpg/cpg_multiclock_env.py), [совместимость Warp/Torch](modules/lab_compat.py).
