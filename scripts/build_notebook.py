"""Generate an offline source bundle, a self-contained Colab and a project zip."""

import base64
import io
import json
import sys
import textwrap
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bundle import sources


def build():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for path in sources():
            archive.writestr(
                ZipInfo(path.as_posix()), path.read_bytes(), compress_type=ZIP_DEFLATED
            )
    payload = base64.b64encode(buffer.getvalue()).decode()
    cells = []

    def add(kind, body):
        cell = {
            "cell_type": kind,
            "metadata": {},
            "id": f"hw04-{len(cells):02}",
            "source": textwrap.dedent(body).strip().splitlines(True),
        }
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    def md(text):
        add("markdown", text)

    def code(text):
        add("code", text)

    md("""
    # ДЗ 4 · Как DPO и GRPO меняют качество решения задач GSM8K

    **Первый запуск** · Выберите GPU T4 в настройках Colab и нажмите «Выполнить все». В режиме **smoke** выполняются сбор 64 решений, по одному шагу каждого тренера и оценка на восьми задачах. Код встроен. Данные и базовые веса загрузятся автоматически.

    **Полное задание** · После проверки переключите режим и снова выполните все ячейки. Сохраняйте одно имя папки для всех сессий.

    | Режим | Что выполняется |
    |---|---|
    | **dpo** | База, сбор 2000 решений и три значения β |
    | **grpo** | 250 шагов по 8 решений и оценка на dev |
    | **main** | Обе предыдущие сессии подряд |
    | **summary** | Пересчёт таблицы и графика по сохранённым данным без GPU |
    | **final** | Выбор DPO на dev, три тестовых файла, повторная генерация и архив |
    | **all** | main и final подряд |
    | **custom** | Только этапы из STAGES, например `base pairs dpo` или `dpo05 dpo30 grpo` |

    **Если обучение прошло на Mac** · Для финальной проверки на T4 выберите `final`, укажите новую папку RUN_FOLDER и при запросе загрузите `hw04_for_t4.zip`. Если кнопка загрузки не работает, загрузите архив через панель «Файлы» в /content, дождитесь окончания загрузки, отметьте USE_FILES_PANEL и повторите запуск. Если папка результатов уже содержит settings.json, Colab продолжит этот прогон без импорта архива.

    На T4 закладывайте ориентировочно 5–7 часов на полный цикл. При разрыве соединения повторите тот же режим. Не запускайте две сессии с записью в одну папку одновременно.
    """)
    code("""
    #@title 1. Режим и папка результатов
    MODE = "smoke" #@param ["smoke", "dpo", "grpo", "main", "summary", "final", "all", "custom"]
    STAGES = "base pairs dpo" #@param {type:"string"}
    SAVE_TO_DRIVE = True #@param {type:"boolean"}
    RUN_FOLDER = "runs_v2" #@param {type:"string"}
    DOWNLOAD_ZIP = True #@param {type:"boolean"}
    USE_FILES_PANEL = False #@param {type:"boolean"}

    import json
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    if not RUN_FOLDER.strip() or Path(RUN_FOLDER).name != RUN_FOLDER or RUN_FOLDER in {".", ".."}:
        raise ValueError("Укажите одно имя папки без пути")
    if MODE != "summary":
        if not __import__("shutil").which("nvidia-smi"):
            raise RuntimeError("Выберите Среда выполнения → Сменить среду выполнения → T4 GPU")
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
    if SAVE_TO_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        storage = Path("/content/drive/MyDrive")
        if not storage.is_dir():
            raise RuntimeError("Google Drive не подключён")
    else:
        storage = Path("/content")
        print("Без Drive результаты будут потеряны при удалении виртуальной машины.")
    runs = storage / "hw04_dpo_grpo" / RUN_FOLDER
    result = runs / ("smoke" if MODE=="smoke" else "main")
    print("Результаты", result)
    """)
    code(
        """
    #@title 2. Распаковать встроенный проект и проверить окружение
    import base64
    import io
    import zipfile

    project = Path(tempfile.mkdtemp(prefix="hw04_", dir="/content"))
    payload = "__PAYLOAD__"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
        archive.extractall(project)

    def run_python(*args):
        env = dict(os.environ, TOKENIZERS_PARALLELISM="false", MPLBACKEND="Agg",
                   PYTHONUNBUFFERED="1", HF_HUB_DISABLE_TELEMETRY="1")
        subprocess.run([sys.executable, "-u", *map(str, args)], cwd=project, env=env, check=True)

    # Отдельные процессы видят установленные версии даже после импорта других библиотек в Colab.
    if MODE != "summary":
        run_python("-m", "pip", "install", "-q", "-r", "requirements.txt")
        run_python("-c", "import torch, trl, transformers, peft, datasets; from trl import DPOTrainer,GRPOTrainer; print(torch.__version__,trl.__version__,transformers.__version__,peft.__version__,datasets.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))")
    run_python("prepare_data.py")
    run_python("-m", "unittest", "discover", "-s", "tests", "-q")
    print("Проект", project)
    """.replace("__PAYLOAD__", payload)
    )
    md("""
    ## 3. Запуск

    Используется одна выборка из 500 задач. Три DPO-адаптера обучаются с нуля на общих парах при β = 0.1, 0.05, 0.3. Для β = 0.05 дополнительно оцениваем сохранение на шаге 50 при его наличии. GRPO начинает с той же базовой модели. Если у метода на dev менее 97% ответов в формате, проверяем тот же адаптер с уменьшенным вкладом LoRA. Сначала α = 16, затем при необходимости α = 8. Эти проверки не требуют нового обучения. Если формат DPO всё ещё ниже 97%, дообучаем свежую LoRA на парах из самых коротких верных и самых длинных ошибочных ответов исходных групп, без новых генераций. Если точность упала ниже базовой, проверяем тот же подход с первым ошибочным ответом вместо самого длинного. Проверяем число фактически оценённых решений в журнале наград. В smoke бюджеты сокращены и не сравниваются.

    Сбор пар и предсказания сохраняются после каждой пачки. Тренеры сохраняют последние две контрольные точки с интервалом 25 шагов. Первичная компиляция ядер может занять несколько минут.
    """)
    code("""
    #@title Запустить выбранные этапы
    if MODE == "final" and not (result/"settings.json").exists():
        if USE_FILES_PANEL:
            transfer = Path("/content/hw04_for_t4.zip")
            if not transfer.is_file() or not zipfile.is_zipfile(transfer):
                raise ValueError("Дождитесь загрузки hw04_for_t4.zip в /content через панель «Файлы»")
        else:
            from google.colab import files
            print("Загрузите hw04_for_t4.zip из runs_mac")
            uploaded = files.upload()
            if len(uploaded) != 1:
                raise ValueError("Ожидается один архив с результатами Mac")
            transfer = io.BytesIO(next(iter(uploaded.values())))
            del uploaded
        with zipfile.ZipFile(transfer) as bundle:
            if "main/settings.json" not in bundle.namelist() or "main/selection.json" not in bundle.namelist():
                raise ValueError("Нужен архив hw04_for_t4.zip")
            for item in bundle.namelist():
                if not item.startswith("main/") or ".." in Path(item).parts or not item.endswith((".json",".jsonl",".safetensors")):
                    raise ValueError(f"Недопустимый путь {item}")
            for item in sorted(bundle.namelist(), key=lambda s: s == "main/settings.json"):
                bundle.extract(item, runs)
        del transfer
    args = ["run.py", "--runs", runs, "--mode", MODE]
    if MODE == "custom":
        args += ["--stages", *STAGES.split()]
    run_python(*args)
    if MODE == "smoke":
        print("Проверка завершена. Выберите dpo, затем grpo и final либо запустите all.")
    """)
    md("""
    ## 4. Сравнение на dev

    Время сбора пар в минутах указано отдельно. Оно общее для трёх DPO-прогонов. Значение p относится к парному сравнению с базой на dev. Порог 95% формата преподаватели проверяют на тесте у каждого адаптера.
    """)
    code("""
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import Image, display


    def load(path):
        return json.loads(path.read_text())

    if (result/"pairs_stats.json").exists():
        print("Сбор пар", load(result/"pairs_stats.json"))
    df = pd.read_csv(result/"details.csv").set_index("name") if (result/"details.csv").exists() else pd.DataFrame()
    if not df.empty:
        display(df.round(4))
        if MODE != "smoke":
            for name in df.index:
                if name != "base" and df.loc[name,"format_share"]<0.95:
                    print(f"Внимание, {name} на dev даёт только {df.loc[name,'format_share']:.1%} ответов в формате. На тесте для каждого адаптера нужно ≥95%.")
        fig, axes = plt.subplots(1,2,figsize=(13,3.8),layout="constrained")
        (df[["dev_accuracy","format_share"]]*100).rename(columns={"dev_accuracy":"Точность","format_share":"Формат"}).plot.barh(ax=axes[0],color=["#145F65","#82C5B1"])
        axes[0].set(xlabel="Доля задач, %",xlim=(0,105),ylabel="")
        axes[0].axvline(95,color="#B85C38",ls="--",lw=1)
        df.mean_answer_tokens.plot.barh(ax=axes[1],color="#367A9F")
        axes[1].set(xlabel="Средняя длина ответа, токены",ylabel="")
        display(fig)
        plt.close(fig)
    if (result/"reward_curve.png").exists():
        display(Image(filename=str(result/"reward_curve.png"),width=850))
    """)
    md("""
    ## 5. Проверка решений и выгрузка

    Просмотрите пять ошибок. Определите первый неверный шаг и сравните с эталоном. В `inspect.jsonl` отмечены короткие ответы до маркера и повторы маркера. Проверьте вручную, есть ли попытки получить награду без решения.

    В **final** и **all** скрипт повторяет генерацию на 64 задачах для каждого адаптера. Если проверка не пройдена, откройте `replay/audit.json` в папке результатов. Архив в этом случае называется `hw04_review.zip`. Загрузите адаптеры из `adapters` в релиз или на Hugging Face и внесите ссылки в README. В `project` завершите черновик отчёта. Папка `diagnostics` только для личного анализа.
    """)
    code("""
    #@title Примеры с dev и архив
    def records(path):
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not df.empty:
        chosen = df.sort_values("dev_accuracy", ascending=False).drop(index="base", errors="ignore")
        if MODE in ("all","final"):
            selected = load(result/"selection.json")
            chosen = chosen.loc[[selected["dpo"], selected["grpo"]]].sort_values("dev_accuracy", ascending=False)
        if not chosen.empty:
            name = chosen.index[0]
            print("Примеры", name)
            errors = records(result/name/"errors.jsonl")
            different = list({r["reason"]:r for r in errors}.values())
            for row in (different + [r for r in errors if r not in different])[:5]:
                print(row["id"], row["reason"], row["question"], sep=" · ")
                print("Ответ модели",row["text"])
                print("Эталон",row["solution"],chr(10))
            for n in chosen.index:
                suspects = records(result/n/"inspect.jsonl")
                print(n, "кандидатов для проверки",len(suspects))
                for row in sorted(suspects,key=lambda r:not r["correct"])[:2]:
                    print(row["id"],row["text"],"Эталон",row["reference"])
    if MODE in ("all","final"):
        print("Выбраны",load(result/"selection.json"))
        print("Повторная генерация",load(result/"replay/audit.json"))
        failed = load(result/"replay/audit.json")["failures"]
        target = result/("hw04_review.zip" if failed else "hw04_submission.zip")
        if failed:
            print("Требуется доработка перед сдачей",failed)
        print("Архив", target)
        if DOWNLOAD_ZIP:
            from google.colab import files
            files.download(str(target))
    """)
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "name": "hw04_colab.ipynb"},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = Path("hw04_colab.ipynb")
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    with ZipFile("hw04_dpo_grpo.zip", "w", ZIP_DEFLATED) as z:
        for p in [*sources(), path]:
            z.write(p, "hw04_dpo_grpo/" + p.as_posix())


if __name__ == "__main__":
    build()
