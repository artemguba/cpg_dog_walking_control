Go2: управляемые аллюры по Walk These Ways

Версия 0.1.1: исправлен ранний импорт реализации JointPositionAction.
Конфиг теперь хранит фабрику; реализация загружается только при создании
ActionManager после старта Isaac Sim. Проверки CPU: 17, включая импорт.
После исправления 0.1.1 проверка на целевой Ubuntu прошла: 32 среды,
10 обновлений PPO, 240/240 шагов, сохранение checkpoint и нормальное
завершение SimulationContext. Время обучения в логе: 13.25 секунды.

Для вашей уже работающей среды isaacsim6_gui, Isaac Sim 6.0.0.1,
Isaac Lab v3.0.0-beta2, Python 3.12, torch 2.11 + cu128 и skrl 2.1.
Переустанавливать зависимости или менять драйвер не требуется.

Это перенос ядра метода: фазовые команды, часы лап, награды за контакты,
история наблюдений и PPO. Полная авторская система адаптации Go1 здесь
не воспроизведена. Подробности и ограничения перечислены в PORT_NOTES.txt.
При изменении кода или новой установке сначала выполните короткий smoke.

Одна новая модель обучается переключаться между четырьмя аллюрами:
  trot  — рысь, диагональные пары;
  pace  — иноходь, левые/правые пары;
  bound — синхронные передние/задние пары;
  pronk — прыжки всеми четырьмя лапами.
Bound не является асимметричным галопом. Галоп не добавлен к авторским
четырём пресетам произвольным переименованием.

1. Перенос и проверка

Скопируйте go2_wtw_bundle.zip на Ubuntu как ~/go2_wtw_bundle.zip.
Затем выполните:

conda activate "$HOME/.conda/envs/isaacsim6_gui" &&
cd "$HOME/IsaacLab3" &&
unzip -n "$HOME/go2_wtw_bundle.zip" -d "$HOME/IsaacLab3" &&
python go2_wtw_bundle/run_wtw.py check

unzip -n сохраняет уже существующие файлы. Если каталог go2_wtw_bundle
уже содержит старую версию этого переноса, сначала переименуйте его.
Старый go2_gaits_bundle относится к предыдущему эксперименту; это другой код.

Проверка вызова без запуска симулятора:

python go2_wtw_bundle/run_wtw.py train --num_envs 32 --max_iterations 10 --headless --dry-run

2. Короткая проверка обучения

PYTHONUNBUFFERED=1 ./isaaclab.sh -p go2_wtw_bundle/run_wtw.py train \
  --num_envs 32 --max_iterations 10 --switch-seconds 2 \
  --device cuda:0 --headless 2>&1 | tee go2_wtw_smoke.log

Ожидаем 2100 входов policy, одну активную награду wtw и завершение 240/240.
Это 10 обновлений PPO по 24 шага; обученной походки ещё не будет.
Двухсекундные команды нужны только для проверки смены аллюров.
Сначала проверьте отсутствие traceback и нормальное сохранение checkpoint.

3. Основная тренировка с нуля

PYTHONUNBUFFERED=1 ./isaaclab.sh -p go2_wtw_bundle/run_wtw.py train \
  --gaits trot,pace,bound,pronk \
  --num_envs 4096 --max_iterations 3000 \
  --device cuda:0 --headless 2>&1 | tee go2_wtw_train.log

3000 обновлений = 72000 шагов в счётчике. Это начальный бюджет опыта,
а не авторский критерий сходимости или обещание выучить все аллюры.
Команды по умолчанию: скорость вперёд 0.5–1.2 м/с, частота 2–3 Гц,
подъём стопы 0.05–0.12 м; duty factor 0.5. Смена команд через 8–12 с.
Направление пока прямое: боковая скорость и поворот равны нулю.

Логи и модели сохраняются отдельно:
  ~/IsaacLab3/logs/skrl/unitree_go2_wtw/<каталог запуска>/
Обычный Go2 Flat и его checkpoint этот перенос не изменяет.
Checkpoint старого Flat или предыдущего Gaits не совместим с этой сетью.

Во втором терминале с тем же conda-окружением:

tensorboard --logdir "$HOME/IsaacLab3/logs/skrl/unitree_go2_wtw"

Оценивайте вместе reward, tracking_linear/tracking_yaw и показатели
contact_adherence_<аллюр>, force_score_<аллюр>, velocity_score_<аллюр>.
Высокая общая награда ещё не доказывает правильность каждого аллюра.
Для контактов дополнительно нужны просмотр и запись фактических касаний.

4. Просмотр конкретного checkpoint

Найдите каталог именно основной тренировки, а не smoke:

ls -lt "$HOME/IsaacLab3/logs/skrl/unitree_go2_wtw"

Укажите настоящий путь к существующему файлу из его checkpoints/.
В следующей строке замените ИМЯ_ЗАПУСКА и ИМЯ_ФАЙЛА:

CHECKPOINT="$HOME/IsaacLab3/logs/skrl/unitree_go2_wtw/ИМЯ_ЗАПУСКА/checkpoints/ИМЯ_ФАЙЛА.pt"

Иноходь с постоянными параметрами и записью контактов:

./isaaclab.sh -p go2_wtw_bundle/run_wtw.py play \
  --checkpoint "$CHECKPOINT" --gait pace --num_envs 1 \
  --frequency 2.5 2.5 --swing-height 0.08 0.08 --speed 0.8 0.8 \
  --contact-log "$HOME/IsaacLab3/go2_wtw_contacts.csv" \
  --device cuda:0 --viz kit --real-time

Автоматический цикл четырёх аллюров одной моделью:

./isaaclab.sh -p go2_wtw_bundle/run_wtw.py play \
  --checkpoint "$CHECKPOINT" --gaits trot,pace,bound,pronk \
  --switch-seconds 10 --num_envs 1 \
  --device cuda:0 --viz kit --real-time

Требуется модель, обученная на всех запрашиваемых аллюрах. Выбор имени
через --gait не превращает невыученный аллюр в готовый навык.
Смена командами через терминал здесь означает пресет запуска/автоцикл;
отдельного игрового меню или геймпад-интерфейса в комплекте нет.

5. Полезные параметры

--gaits trot,pace,bound,pronk   Набор аллюров для обучения или автоцикла.
--gait pace                    Один постоянный аллюр.
--frequency 2 3                Диапазон частоты, Гц.
--swing-height 0.05 0.12        Диапазон подъёма стопы, м.
--speed 0.5 1.2                Диапазон скорости вперёд, м/с.
--switch-seconds 10            Центр диапазона смены при обучении;
                               точный интервал автоцикла при просмотре.
--contact-log FILE             CSV контактов первой среды при просмотре.
--dry-run                      Показать настройки без запуска Isaac Sim.

Для повторного опыта сохраняйте папку запуска целиком: checkpoint,
params/env.yaml, params/agent.yaml и журнал. Новый запуск с --checkpoint
загружает совместимую модель; состояние среды и фазы эпизодов начинается
заново. Это не точное продолжение всего состояния симуляции.

Авторская работа и исходники:
https://gmargo11.github.io/walk-these-ways/
https://github.com/Improbable-AI/walk-these-ways
