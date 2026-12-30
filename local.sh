#!/bin/bash
# Запуск из каталога практики. Только локальные библиотеки и кэш.
set -eu
export MUJOCO_GL=cgl VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/../.cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch"
export PYTHONUNBUFFERED=1
PY="$(cd ../.venv/bin && pwd)/python"
if [[ $(uname -s) = Darwin ]]; then
    # В PyAV 15.1 есть FFmpeg 7. TorchCodec ищет те же библиотеки по старшей версии.
    libs="$XDG_CACHE_HOME/ffmpeg7"
    mkdir -p "$libs"
    for src in "$PWD"/../.venv/lib/python*/site-packages/av/.dylibs/lib{av*,sw*}.*.dylib; do
        [[ -f "$src" ]] || continue
        file=${src##*/}
        short=$(echo "$file" | cut -d. -f1,2)
        [[ -e "$libs/$short.dylib" ]] || ln -sfn "$src" "$libs/$short.dylib"
    done
    export DYLD_LIBRARY_PATH="$libs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
exec "$PY" "$@"
