"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

MODEL_COLOURS = {"visible": "#2a78d6", "thermal": "#eb6834", "early_fusion": "#1baf7a",
                 "late_fusion": "#eda100", "heat_rule": "#e87ba4", "majority": "#898781"}


def models_and_conditions(rows):
    """The model names and the (degradation, level) pairs, in the order they first appear."""
    models = []
    conditions = []
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
        condition = (row["degradation"], row["level"])
        if condition not in conditions:
            conditions.append(condition)
    return models, conditions


def summarise(rows, metric):
    """Dictionary (model, degradation, level) -> {"mean", "std", "seeds"}: the metric over the seeds."""
    values = {}
    for row in rows:
        key = (row["model"], row["degradation"], row["level"])
        if key not in values:
            values[key] = []
        values[key].append(row[metric])
    summary = {}
    for key in values:
        numbers = torch.tensor(values[key])
        std = 0.0
        if len(numbers) > 1:
            std = numbers.std().item()
        summary[key] = {"mean": numbers.mean().item(), "std": std, "seeds": len(numbers)}
    return summary


def markdown_table(rows, metric):
    """One line per model, one column per condition, in percent (mean ± std over the seeds)."""
    summary = summarise(rows, metric)
    models, conditions = models_and_conditions(rows)
    header = "| model |"
    line = "|---|"
    for kind, level in conditions:
        if kind == "clean":
            header += " clean |"
        else:
            header += f" {kind} {level:g} |"
        line += "---:|"
    lines = [header, line]
    for model in models:
        text = f"| {model} |"
        for kind, level in conditions:
            cell = summary[(model, kind, level)]
            text += f" {100 * cell['mean']:.1f}"
            if cell["seeds"] > 1:
                text += f" ± {100 * cell['std']:.1f}"
            text += " |"
        lines.append(text)
    return "\n".join(lines)


def kind_table(rows):
    """Clean crops: the share of correct answers on each kind of crop, per model (mean over the seeds)."""
    kinds = ["pedestrian", "near", "warm", "random"]
    models, conditions = models_and_conditions(rows)
    lines = ["| model | pedestrian | near | warm | random |", "|---|---:|---:|---:|---:|"]
    for model in models:
        text = f"| {model} |"
        for kind in kinds:
            values = []
            for row in rows:
                if row["model"] == model and row["degradation"] == "clean" and kind in row["accuracy_by_kind"]:
                    values.append(row["accuracy_by_kind"][kind])
            if len(values) == 0:
                text += " - |"
            else:
                text += f" {100 * sum(values) / len(values):.1f} |"
        lines.append(text)
    return "\n".join(lines)


def save(fig, path):
    """Save a figure into an image file and free its memory."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(histories, path):
    """One panel per network: the training and validation loss at every epoch, for every seed."""
    networks = []
    for name in histories:
        for seed in histories[name]:
            if "train_loss" in histories[name][seed] and name not in networks:
                networks.append(name)
    if len(networks) == 0:
        return
    fig, axes = plt.subplots(1, len(networks), squeeze=False)
    fig.set_size_inches(4 * len(networks), 3.5)
    for i, name in enumerate(networks):
        ax = axes[0, i]
        first = True
        for seed in histories[name]:
            history = histories[name][seed]
            ax.plot(history["epoch"], history["train_loss"], color="#2a78d6",
                    label="training loss" if first else None)
            ax.plot(history["epoch"], history["val_loss"], color="#eb6834",
                    label="validation loss" if first else None)
            best = history["best_epoch"]
            ax.scatter(best, history["val_loss"][best - 1], color="#eb6834", zorder=3,
                       label="best epoch (saved)" if first else None)
            first = False
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.set_xticks(history["epoch"])
    axes[0, 0].set_ylabel("loss")
    axes[0, 0].legend()
    save(fig, path)


def plot_comparison(rows, metric, path):
    """One panel per kind of degradation: every model, from clean to the strongest level."""
    summary = summarise(rows, metric)
    models, conditions = models_and_conditions(rows)
    fig, axes = plt.subplots(1, 3, sharey=True)
    fig.set_size_inches(13, 4)
    for i, kind in enumerate(["dark", "blur", "noise"]):
        levels = [level for name, level in conditions if name == kind]
        ax = axes[i]
        for model in models:
            values = [100 * summary[(model, "clean", 0)]["mean"]]
            for level in levels:
                values.append(100 * summary[(model, kind, level)]["mean"])
            ax.plot(range(len(values)), values, marker="o", color=MODEL_COLOURS.get(model, "black"),
                    label=model)
        ax.set_xticks(range(len(levels) + 1), ["clean"] + [f"{level:g}" for level in levels])
        ax.set_title(f"visible crops: {kind}")
    axes[0].set_ylabel(metric.replace("_", " ") + " (%)")
    axes[0].legend()
    save(fig, path)
