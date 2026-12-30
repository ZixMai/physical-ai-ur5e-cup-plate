# Проверка и воспроизведение

[Отчёт](REPORT.md) · [Манифест](submission.json) · [Список контрольных сумм](SHA256SUMS)

## Проверить уже собранный комплект

Распакуйте в отдельный каталог. Корень содержит submission.json. Для проверки описи нужен только Python 3.12. Предполагается уже установленный интерпретатор. Для запуска симулятора на Apple Silicon использовались uv и графическая сессия macOS. Запускать команды следует из корня распакованного комплекта. Путь ../.venv относится к родительской папке этого каталога. Для чистого опыта используйте собственную папку, чтобы не менять существующее окружение.

```bash
python3.12 verify_release.py
uv venv --no-python-downloads --python 3.12 ../.venv
uv pip install --python ../.venv/bin/python -r mac-freeze.txt
bash local.sh -m pytest -q
```

Для Linux нужно исходное окружение из [README](README.md) и подходящий бэкенд MuJoCo. Вместо `bash local.sh` используйте Python из такого окружения. В комплекте есть модули `physical_ai/mixture.py` и `physical_ai/gentle.py` для десериализации PPO. Работайте из этого дерева, загрузка одним базовым шаблоном без модуля не проверена. Перед TorchScript-попыткой вызывайте reset() модели. Штатный evaluate делает это автоматически.

Технический прогон без перезаписи исходных свидетельств, по одной попытке с общим стартом. Для полной контрольной таблицы укажите 50 и 90000. Для изменённой сцены добавьте `--parameters configs/holdout_light.json`, `--parameters configs/holdout_surface.json` или `--parameters configs/holdout_friction.json`, выберите отдельный выходной файл. Оценка четверти использует `ablation/quarter/best.ts`.

```bash
for m in rl baseline proprio robust; do
  if [ "$m" = rl ]; then
    kind=rl
    file=last.zip
  else
    kind=bc
    file=best.ts
  fi
  bash local.sh -m physical_ai.evaluate --robot ur5e --task cup_plate \
    --kind "$kind" --checkpoint "artifacts/ur5e/cup_plate/$m/$file" \
    --episodes 1 --seed 80000 --out "recheck/$m.json"
done
```

Повторить только обучение четырёх вариантов ContextBC на переданных данных можно командой `bash local.sh -c 'from context_bc import fit; [fit(m) for m in ("baseline","proprio","quarter","robust")]'`. Она создаст локальные веса в runs/context и кэш в runs/ur5e/cup_plate/cache. Эталонные файлы в artifacts останутся на месте. После повторного обучения нельзя смешивать старые оценки с новыми весами. Для отдельных оценок используйте CLI выше и новые пути.

## Полный опыт с нуля

Для новых запусков подготовьте чистую рабочую копию без каталогов data, runs и training. Можно начать в соседнем каталоге, не удаляя оригиналы.

```bash
mkdir ../rerun
cp -R physical_ai assets configs scenes tests *.py local.sh requirements.txt ../rerun/
mkdir -p ../rerun/runs/scenes
cd ../rerun
bash local.sh protocol.py plan
bash local.sh -m physical_ai.scene_tools --robot ur5e --task cup_plate --snapshot runs/scene.png
bash local.sh -m physical_ai.train_curriculum --recipe configs/ppo_calibrated.json --target ur5e/cup_plate --out runs/ppo
bash local.sh protocol.py select
```

Последняя команда оценивает A, переносит неизменённые стадии, обучает B и оценивает B. При результате ниже 40/50 у обоих она преднамеренно останавливается с сообщением о недопуске. В описанном запуске произошло именно это. Проверьте два файла PPO_A.json и PPO_B.json в runs/measure перед переходом к C. Гипотезу о разрыве между смежными фазами проверяли так.

```bash
bash local.sh inspect_rl.py runs/ppo/stage_{010,011,012,021}/last.zip
bash local.sh bridge.py runs/ppo/stage_010/last.zip bridge 67 60 0.00015 1 1 4
bash local.sh train_dual.py dual 2
bash local.sh admit.py dual
bash local.sh train_gentle.py
for steps in 11520 23040 34560 46080; do
    bash local.sh contact_eval.py "runs/gentle/step_${steps}.zip:pilot_${steps}:50000:5:base"
done
cp runs/gentle/step_34560.zip runs/gentle/last.zip
cp runs/gentle/step_34560.json runs/gentle/last.json
bash local.sh admit.py gentle
```

При различиях в арифметике, библиотеке или архитектуре процессора обучение может пойти по другой траектории. Для продолжения обязательно наличие runs/selection.json с контрольной суммой допущенного эксперта. До сбора проверьте имя runs/gentle/last.zip и долю успехов. Выбор 34 560 относится к поставленному запуску. При другом результате повторно выберите вариант по пилоту из плана. При наличии только поставленного эксперта C для дообучения достаточно скопировать папку runs/dual в новую рабочую копию, затем запустить train_gentle.py. Для admit.py gentle нужны также три исходных измерения PPO_A, PPO_B и PPO_dual. Для C требуется удачная ветвь переноса из stage_010. Если она не воспроизвелась, используйте для проверки поставленные веса из artifacts и прилагаемые демонстрации.

```bash
for group in train validation test holdout; do
  for k in light surface friction; do
    bash local.sh -m physical_ai.scene_tools --parameters "configs/${group}_$k.json" --snapshot "runs/scenes/${group}_$k.png"
  done
done
bash local.sh protocol.py clean augment
bash local.sh first_frames.py
bash local.sh pilot.py proprio
bash local.sh pilot.py robust
bash local.sh context_bc.py proprio robust
bash local.sh -c 'from context_bc import fit; fit("baseline"); fit("quarter")'
bash local.sh benchmark.py rl/base rl/light rl/surface rl/friction
bash local.sh benchmark.py baseline/base quarter/base
bash local.sh benchmark.py proprio/base proprio/light proprio/surface proprio/friction
bash local.sh benchmark.py robust/base robust/light robust/surface robust/friction
bash local.sh contact_eval.py runs/dual/last.zip:old_rl:90000:50:base
bash local.sh contact_eval.py runs/context/robust/best.ts:extra_robust:120000:100:base
bash local.sh showcase.py
```

## Сверка готовых моделей с контактами

В поставке параметры оценки в runs/measure содержат рабочие пути до экспорта. Для проверки готовых файлов достаточно указать пути из submission.json. Для старого варианта с камерой сохранён отдельный экспорт. Команды пишут в новые файлы. Формат аргумента contact_eval.py состоит из пути, имени результата, первого seed, количества попыток и варианта сцены, разделённых двоеточиями.

```bash
bash local.sh contact_eval.py runs/dual/last.zip:recheck_old_rl:90000:50:base
bash local.sh contact_eval.py runs/previous/best.ts:recheck_old_bc:90000:50:base
bash local.sh -c 'from showcase import run; run(("old_robust","ridge_robust_base"),90000,"camera")'
bash local.sh contact_eval.py artifacts/ur5e/cup_plate/rl/last.zip:recheck_rl:90000:50:base
for m in baseline proprio robust; do
    bash local.sh contact_eval.py "artifacts/ur5e/cup_plate/$m/best.ts:recheck_$m:90000:50:base"
done
bash local.sh contact_eval.py ablation/quarter/best.ts:recheck_quarter:90000:50:base
```

Для повторной записи сравнения из сохранённых моделей используйте `bash local.sh showcase.py` в рабочей копии. Программа повторно симулирует две траектории и рендерит их сбоку. Время в кадре указано с начала симуляции. Между 5,40 и 7,15 секунды показ замедлен в пять раз. После завершения более короткой попытки её последнее положение остаётся в кадре. Для русских подписей нужен Arial или DejaVu Sans.

[Результаты](runs/measure) включают контрольные суммы фактически измеренных весов. В [таблице экспортов](exports.json) они сопоставлены с обезличенными версиями TorchScript. Сохранены [логи обучения](training), [сцены](configs), [выбор эксперта](runs/selection.json) и [первые кадры](runs/first). В последнем каталоге лежат массивы uint8 RGB до потерь при видеосжатии и хеши исходных журналов. Их можно восстановить по seed и параметрам сцены с помощью `bash local.sh first_frames.py`. Процедура использует только RGB наблюдений сброса. Для обучения на переданных данных повторный рендер не требуется.

Файлы `bundle.py` и `selfcheck.py` используются при подготовке выпуска. Первый предназначен для исходного рабочего дерева с промежуточными весами и логами. Второй запускает четыре экспортированные модели и обновляет файлы в selfcheck. Не перезаписывайте файлы описи в контрольной копии.
