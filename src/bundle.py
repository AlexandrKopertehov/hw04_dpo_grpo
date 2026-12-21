"""Build a public project separately from adapters and private diagnostics."""

from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from src.common import read, save, write


def sources():
    files = [
        Path(s)
        for s in (
            ".gitignore",
            "README.md",
            "requirements.txt",
            "configs/experiments.json",
        )
    ]
    for folder in (".", "src", "scripts", "tests"):
        files.extend(sorted(Path(folder).glob("*.py")))
    return files


def draft(root, cfg, items, selected):
    sample = read(root / "pairs_stats.json")
    audit = read(root / "replay/audit.json")["stats"]
    by_name = {r["name"]: r for r in items}
    dpo, grpo = by_name[selected["dpo"]], by_name[selected["grpo"]]
    curve = read(root / "grpo/curve.json")
    first, last = [
        mean(row["reward"] for row in part) for part in (curve[:20], curve[-20:])
    ]
    spread = [r["dev_accuracy"] for r in items if r["name"] in cfg["dpo_betas"]]
    lines = [
        "# DPO и GRPO на GSM8K",
        "",
        "**Черновик.** Дополнить выводы и разбор ошибок перед сдачей.",
        "",
        "## Эксперимент",
        "",
        (
            f"На {cfg['questions']} задачах train (seed {cfg['seed']}) базовая Qwen3.5-0.8B сгенерировала по {cfg['group']} решения при T={cfg['temperature']}, top-p={cfg['top_p']}. "
            f"Из {sample['generations']} генераций получено {sample['mixed']} пар. В {sample['all_correct']} группах верны все решения, в {sample['all_wrong']} нет верных решений. Сбор занял {sample['minutes']:.2f} мин. "
            "Из каждой смешанной группы взяты первое верное и первое неверное решения. В абляции β используются одни и те же пары. Дополнительный вариант dpo05_compact, если он присутствует в таблице, использует кратчайший верный и самый длинный неверный ответ из этих же групп."
        ),
        "",
        (
            f"LoRA на всех линейных слоях, r={cfg['rank']}, α={cfg['alpha']}, без dropout. DPOTrainer, одна эпоха, эффективный батч 4 пары, lr={cfg['dpo_lr']}. "
            f"GRPOTrainer, lr={cfg['grpo_lr']}, β={cfg['grpo_beta']}, {cfg['steps']} шагов по {cfg['grpo_batch']} генераций. Награда равна 1 при верном числе после #### и 0 иначе. "
            "Промпт одинаковый для всех моделей. На dev и тесте применяется жадная генерация до 256 новых токенов без режима размышлений."
        ),
        "",
        "## Результаты на dev",
        "",
        "| Метод | β | Генерации | Обучение, мин | Пик обучения, ГиБ | Точность | Формат | Токены | p к базе |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in items:
        p = "—" if r["p_value"] is None else f"{r['p_value']:.4g}"
        beta = r["beta"] if r["beta"] is not None else "—"
        peak = "—" if r["peak_gib"] is None else f"{r['peak_gib']:.2f}"
        lines.append(
            f"| {r['name']} | {beta} | {r['generations']} | {r['train_minutes']:.2f} | {peak} | {r['dev_accuracy']:.2%} | {r['format_share']:.2%} | {r['mean_answer_tokens']} | {p} |"
        )
    lines += [
        "",
        f"Для теста выбраны {dpo['name']} и {grpo['name']}. Варианты с суффиксами a16 и a8 повторно используют те же веса с уменьшенным α. Время их обучения и шага 50 повторно не суммируется. При выборе отдавался приоритет доле формата до 97%, затем точности на dev. Время подготовки пар указано отдельно. Значения p рассчитаны двусторонним точным тестом Макнемара против базы на dev.",
        "",
        "![Награда GRPO](reward_curve.png)",
        "",
        (
            f"При {cfg['budget']} генерациях разность точности ({dpo['name']} минус {grpo['name']}) равна {(dpo['dev_accuracy'] - grpo['dev_accuracy']) * 100:+.2f} п.п. "
            f"С учётом сбора пар {dpo['name']} занял {sample['minutes'] + dpo['train_minutes']:.2f} мин, GRPO — {grpo['train_minutes']:.2f} мин. "
            f"Размах точности при изменении β в DPO составил {(max(spread) - min(spread)) * 100:.2f} п.п. "
            f"Средняя награда GRPO за первые 20 шагов равна {first:.3f}, за последние 20 — {last:.3f}."
        ),
        "",
        f"Только {dpo['name']} против базы верно решил {dpo['only_new']} задач, только база — {dpo['only_base']}. "
        f"Для GRPO эти числа равны {grpo['only_new']} и {grpo['only_base']}. "
        "Среди ответов с числом доля верных составила "
        + ", ".join(
            f"{r['name']} {r['accuracy_if_formatted']:.2%}"
            if r["format_share"]
            else f"{r['name']} — нет ответов с числом"
            for r in (by_name["base"], dpo, grpo)
        )
        + ".",
        "",
        "TODO. Объяснить различия методов, влияние β, динамику награды и вклад формата. Учесть подбор β по dev и различия в составе ответов с числом.",
        "",
        "## Проверка на тесте",
        "",
        "Точность на закрытом тесте неизвестна. Доля ответов с числом после #### составила "
        + ", ".join(f"{n} {s['format']:.2%}" for n, s in audit.items())
        + ". "
        + f"При повторной генерации на 64 задачах совпало {audit['dpo']['replay']:.2%} чисел DPO и {audit['grpo']['replay']:.2%} GRPO.",
        "",
        "## Ошибки и проверка награды",
        "",
    ]
    for name in selected.values():
        r = next(r for r in items if r["name"] == name)
        lines.append(
            f"- {name} — {r['inspect']} ответов с коротким текстом перед числом или повтором маркера, из них {r['inspect_correct']} верных."
        )
    lines += [
        "",
        "TODO. Проверить примеры вручную, отделить арифметику от неверного понимания условия, оценить ответы без обоснования.",
        "",
    ]
    for i in range(1, 6):
        lines.append(
            f"{i}. TODO. Указать id, модель, ошибочный шаг, правильный ход и тип ошибки."
        )
    lines += [
        "",
        "## Ресурсы",
        "",
        "Оборудование по запускам и время оценки dev, мин — "
        + ", ".join(
            f"{r['name']} ({r.get('device') or 'не записано'}) {r['dev_minutes']:.2f}"
            for r in items
        )
        + ".",
        (
            f"Пик памяти при генерации базы на dev, ГиБ — {by_name['base'].get('dev_peak_gib') or 'нет замера'}. "
            "На MPS показан максимум замеров памяти драйвера Metal с учётом кеша каждые 0,5 с, на CUDA — torch.cuda.max_memory_allocated. В таблице приведено время обучения без оценки."
        ),
    ]
    write(root / "report_draft.md", "\n".join(lines) + "\n")


def package(root, cfg, items, selected):
    draft(root, cfg, items, selected)
    resources = {}
    for method, name in [("base", "base"), *selected.items()]:
        state = read(root / name / "test_state.json")
        resources[method] = {
            k: state[k]
            for k in ("device", "peak_gib", "seconds", "signature")
            if k in state
        }
        resources[method]["count"] = len(state["records"])
        resources[method]["at_limit"] = sum(
            r["tokens"] == 256 for r in state["records"]
        )
    save(root / "test_resources.json", resources)
    failed = read(root / "replay/audit.json")["failures"]
    target = root / ("hw04_review.zip" if failed else "hw04_submission.zip")
    tmp = target.with_suffix(".partial")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for path in sources():
            z.write(path, "project/" + path.as_posix())
        for name in (
            "test_answers_base.jsonl",
            "test_answers_dpo.jsonl",
            "test_answers_grpo.jsonl",
            "experiments.csv",
            "reward_curve.png",
        ):
            z.write(root / name, "project/" + name)
        z.write(root / "report_draft.md", "project/report.md")
        for method, name in selected.items():
            for f in ("adapter_config.json", "adapter_model.safetensors"):
                z.write(root / name / "adapter" / f, f"adapters/{method}/{f}")
        for path in [
            "pairs_stats.json",
            "dpo_train_ids.json",
            "selection.json",
            "settings.json",
            "details.csv",
            "test_resources.json",
            "replay/audit.json",
            "replay/inputs.jsonl",
            "replay/dpo.jsonl",
            "replay/grpo.jsonl",
        ]:
            z.write(root / path, "diagnostics/" + path)
        for r in items:
            for path in (root / r["name"]).glob("*.*"):
                if path.suffix in (".json", ".jsonl") and not path.name.endswith(
                    "_state.json"
                ):
                    z.write(path, "diagnostics/" + path.relative_to(root).as_posix())
    tmp.replace(target)
    print("Архив с черновиком отчёта", target)
