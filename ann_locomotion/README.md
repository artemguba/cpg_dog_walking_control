# Unitree Go2: ходьба с PPO в Isaac Lab

Код и веса из обучения обычной нейронной сети: ровный пол, неровный рельеф,
лестницы и управляемые аллюры по ядру Walk These Ways.
Состояние архива: **11 декабря 2026**.

## Что сохранено

- **Обычная ходьба:** обучение завершено, пользователь подтвердил хорошую ходьбу.
  Команды и исходные конфигурации сохранены; веса ожидаются с Ubuntu.
- **Неровный рельеф:** обучение завершено, 72 000 шагов счётчика skrl.
  Команды и исходные конфигурации сохранены; веса ожидаются с Ubuntu.
- **Лестницы:** дообучение rough-политики на 36 000 шагов, пользователь подтвердил
  улучшение. Сохранены восстановленная ручная конфигурация и отдельный launcher;
  веса и фактические параметры запуска ожидаются с Ubuntu.
- **Аллюры на ровном полу:** полный код `go2_wtw_bundle/`, настоящий
  `models/wtw_flat/best_agent.pt`, исходные `params/env.yaml` и `agent.yaml`.
  Веса проверены на CPU; исходный запуск содержал 72 000 шагов.
- **Аллюры на неровностях:** пользователь указал этот режим, но отдельные код,
  параметры обучения и checkpoint пока не найдены. Найденный WTW `env.yaml`
  явно задаёт `terrain_type: plane`, `terrain_generator: null`.

Подробности проверки диалога: [docs/EXPERIMENTS_RU.md](docs/EXPERIMENTS_RU.md).
Наличие одного checkpoint не означает, что он подходит всем перечисленным задачам.

## Проверенная рабочая среда из диалога

Ubuntu 22.04; Python 3.12; Isaac Sim **6.0.0.1**;
Isaac Lab **v3.0.0-beta2**; skrl **2.1.1**;
torch **2.11.0+cu128**, torchvision **0.26.0+cu128**, torchaudio **2.11.0+cu128**.

Используется уже настроенное окружение `isaacsim6_gui` и каталог `~/IsaacLab3`.
Повторная установка зависимостей не нужна. `./isaaclab.sh -i` может сменить
рабочие версии torch. Старый `~/IsaacLab` использовался для записи лестничных
логов, но его скрипт просмотра оказался несовместим с текущим API skrl.

Из корня клонированного `cpg_dog_walking_control` задайте путь к этому разделу:

```bash
conda activate "$HOME/.conda/envs/isaacsim6_gui"
ARCHIVE="$(pwd)/ann_locomotion"
LAB="$HOME/IsaacLab3"
```

## Запуск найденной модели с аллюрами

```bash
cd "$LAB"
./isaaclab.sh -p "$ARCHIVE/go2_wtw_bundle/run_wtw.py" play \
  --repo "$LAB" \
  --checkpoint "$ARCHIVE/models/wtw_flat/best_agent.pt" \
  --gaits trot,pace,bound,pronk --switch-seconds 10 \
  --num_envs 1 --device cuda:0 --viz kit --real-time
```

Иноходь: замените `--gaits ... --switch-seconds 10` на `--gait pace`.
Пресеты: `trot` — рысь; `pace` — иноходь; `bound` — пары передних/задних ног;
`pronk` — четыре ноги вместе. Асимметричный галоп в этом переносе не реализован.

Одна политика получает команду аллюра. Этот launcher переключает её по таймеру;
клавиатурный переключатель не добавлялся. Наблюдения: **70 × 30 = 2100**, выход:
**12** суставных команд. Скорость обучения 0.5–1.2 м/с вперёд;
повороты, боковой ход и стояние не входили в этот диапазон команд.
Полная авторская система адаптации WTW не воспроизведена:
[PORT_NOTES.txt](go2_wtw_bundle/PORT_NOTES.txt).

## Повторное обучение

Работайте из `IsaacLab3`: там создаются новые логи. `--max_iterations` задаёт
обновления PPO; при `rollouts: 24` значение 3000 даёт 72 000 шагов счётчика.
Это бюджет обучения, а не критерий качества.

```bash
cd "$LAB"
# Обычный ровный пол: 1500 обновлений = 36000 шагов.
./isaaclab.sh -p "$ARCHIVE/scripts/run_standard.py" train flat \
  --repo "$LAB" --num_envs 4096 --max_iterations 1500 \
  --device cuda:0 --viz none

# Обычный неровный рельеф: 3000 обновлений = 72000 шагов.
./isaaclab.sh -p "$ARCHIVE/scripts/run_standard.py" train rough \
  --repo "$LAB" --num_envs 4096 --max_iterations 3000 \
  --device cuda:0 --viz none

# Аллюры, ровный пол: отдельная политика с нуля.
./isaaclab.sh -p "$ARCHIVE/go2_wtw_bundle/run_wtw.py" train \
  --repo "$LAB" --gaits trot,pace,bound,pronk \
  --num_envs 4096 --max_iterations 3000 --device cuda:0 --viz none
```

Стандартные задачи используют установленные конфигурации Isaac Lab.
В диалоге `rough_env_cfg.py` редактировался вручную; класс Flat наследует Rough,
поэтому часть правок может влиять и на Flat. Для исходного распределения
обучения сравните установленный код с `reference/isaaclab/` и фактическими
`params/env.yaml` нужного запуска. Репозиторий не заменяет установленные файлы.

Просмотр обычной flat/rough модели после получения её весов:

```bash
./isaaclab.sh -p "$ARCHIVE/scripts/run_standard.py" play rough \
  --repo "$LAB" --checkpoint /полный/путь/agent_72000.pt \
  --num_envs 4 --device cuda:0 --viz kit --real-time
```

## Лестницы

`configs/stairs/rough_env_cfg_manual_example.py` восстановлен по изменениям
в диалоге; это не выгруженная копия реально исполненного файла.
Отдельный `scripts/go2_stairs.py` задаёт тот же первый этап через переопределения:
80% лестниц, высота 2–10 см, глубина 35 см, скорость 0.3–0.6 м/с.
Этот launcher подготовлен для воспроизводимого нового запуска; историческое
дообучение выполнялось стандартным `train.py` после ручной правки класса.

```bash
# Исходные rough-веса указываются явно.
./isaaclab.sh -p "$ARCHIVE/scripts/go2_stairs.py" train --repo "$LAB" \
  --checkpoint /полный/путь/исходного/agent_72000.pt \
  --num_envs 4096 --max_iterations 1500

./isaaclab.sh -p "$ARCHIVE/scripts/go2_stairs.py" play-up --repo "$LAB" \
  --checkpoint /полный/путь/лестничного/agent_36000.pt --step-height 0.06
./isaaclab.sh -p "$ARCHIVE/scripts/go2_stairs.py" play-down --repo "$LAB" \
  --checkpoint /полный/путь/лестничного/agent_36000.pt --step-height 0.06
```

Подробности: [STAIRS_STAGE1_RU.txt](docs/STAIRS_STAGE1_RU.txt).
При запуске из этого архива всегда передавайте `--repo "$LAB"`.

## Получение оставшихся весов с Ubuntu

Сборщик только читает исходные файлы. Он забирает последние и лучшие веса
из четырёх известных полноценных запусков, YAML-параметры, текущий Go2-код
из обоих каталогов и версии пакетов. Короткие тесты на 240 шагов не выбираются.

```bash
cd "$HOME"
python "$ARCHIVE/scripts/collect_training.py" --output "$HOME/go2_training_export.zip"
```

Если есть отдельное обучение аллюров на неровностях, добавьте его каталог:

```bash
python "$ARCHIVE/scripts/collect_training.py" \
  --output "$HOME/go2_training_export_with_rough_gaits.zip" \
  --run wtw_rough=/полный/путь/к/запуску
```

Архив содержит SHA-256 каждого файла. Загрузите его для завершения переноса;
не заменяйте отсутствующие модели smoke-checkpoint или весами другой задачи.

## Проверки и графики

```bash
python "$ARCHIVE/go2_wtw_bundle/self_check.py"
python "$ARCHIVE/scripts/verify_models.py"
tensorboard --logdir "$LAB/logs/skrl"
```

CPU-проверки подтверждают логику переноса, хеш и архитектуру найденных весов.
Запуск физики и качество всех аллюров повторно на этой Windows-машине не проверены.
`best_agent.pt` выбран по награде обучения, а не по независимому тесту качества.

## Источники и лицензии

- [Isaac Lab v3.0.0-beta2](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0-beta2),
  точные исходники, commit и хеши: `reference/isaaclab/SOURCES.json`.
- [Walk These Ways](https://github.com/Improbable-AI/walk-these-ways/tree/0e7236bdc81ce855cbe3d70345a7899452bdeb1c),
  MIT и сохранённые BSD-уведомления: `go2_wtw_bundle/licenses/`.

Isaac Sim, USD-модель робота и сторонние обученные модели здесь не распространяются.
См. [LICENSE](LICENSE) и [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
