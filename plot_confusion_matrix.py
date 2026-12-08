"""Report figures from 5-fold cross-validation.

The single 80/20 split in train_model.py scores 100% because that one
test set happened to be easy. These figures use every sample once as a
test case (StratifiedKFold, 5 folds) so the matrix shows the mistakes
the model actually makes.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data.csv")


def main():
    df = pd.read_csv(DATA_FILE)
    X = df.drop("label", axis=1)
    y = df["label"]
    labels = sorted(y.unique())

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, X, y, cv=cv)

    acc = accuracy_score(y, y_pred)
    cm = confusion_matrix(y, y_pred, labels=labels)
    n = int(cm.sum())

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    rows = []
    for i, label in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(n - tp - fp - fn)
        rows.append(
            {
                "class": label,
                "samples": int(cm[i, :].sum()),
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn,
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(HERE, "confusion_matrix_metrics.csv"), index=False)

    tp_sum = int(metrics["TP"].sum())
    tn_sum = int(metrics["TN"].sum())
    fp_sum = int(metrics["FP"].sum())
    fn_sum = int(metrics["FN"].sum())

    sns.set_theme(style="white")

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm_norm * 100,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        vmin=0,
        vmax=100,
        linewidths=0.3,
        linecolor="white",
        ax=ax,
        annot_kws={"size": 7},
        cbar_kws={"label": "% of true class"},
    )
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title(
        f"Normalized confusion matrix (5-fold cross-validation)\n"
        f"Accuracy {acc * 100:.2f}%   |   {n - tp_sum} mistakes out of {n} samples",
        fontsize=14,
        pad=12,
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.3,
        linecolor="white",
        ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title(
        f"Confusion matrix counts (5-fold cross-validation)\n"
        f"Accuracy {acc * 100:.2f}%   |   {tp_sum}/{n} correct",
        fontsize=14,
        pad=12,
    )
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "confusion_matrix_counts.png"), dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        "True Positive, True Negative, False Positive, False Negative\n"
        "5-fold cross-validation",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    cards = [
        ("True Positive (TP)", tp_sum, "Predicted the correct sign", "#1b7f4e"),
        ("True Negative (TN)", tn_sum, "Correctly rejected the other signs", "#1f4e79"),
        ("False Positive (FP)", fp_sum, "Predicted a sign that was wrong", "#b85c38"),
        ("False Negative (FN)", fn_sum, "Missed the sign that was shown", "#8c3a3a"),
    ]
    for i, (name, value, note, color) in enumerate(cards):
        ax = fig.add_axes([0.04 + i * 0.24, 0.76, 0.22, 0.16])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=color, transform=ax.transAxes))
        ax.text(0.5, 0.72, name, ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        ax.text(0.5, 0.40, f"{value:,}", ha="center", va="center", color="white", fontsize=26, fontweight="bold")
        ax.text(0.5, 0.14, note, ha="center", va="center", color="white", fontsize=8)

    ax_txt = fig.add_axes([0.04, 0.64, 0.92, 0.10])
    ax_txt.axis("off")
    ax_txt.text(
        0,
        0.5,
        (
            f"Each of the {n} samples is tested once across 5 folds. "
            f"Accuracy = {acc * 100:.2f}%. "
            f"FP and FN are both {fp_sum} because every mistake is a false positive "
            f"for the predicted letter and a false negative for the true letter.\n"
            f"TN is summed one-versus-rest: each sample is a true negative for the letters it is not, "
            f"except where a mistake moves that count into FP or FN."
        ),
        fontsize=10,
        va="center",
    )

    ax_tbl = fig.add_axes([0.04, 0.03, 0.92, 0.60])
    ax_tbl.axis("off")
    display = metrics.copy()
    display.columns = ["Class", "Samples", "TP", "TN", "FP", "FN"]
    table = ax_tbl.table(
        cellText=display.values,
        colLabels=display.columns,
        loc="upper center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.15)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row == 0:
            cell.set_facecolor("#1f4e79")
            cell.set_text_props(color="white", fontweight="bold")
        elif int(display.iloc[row - 1]["FP"]) or int(display.iloc[row - 1]["FN"]):
            cell.set_facecolor("#fde8e4")
        elif row % 2 == 0:
            cell.set_facecolor("#f4f7fb")
        else:
            cell.set_facecolor("white")

    fig.savefig(os.path.join(HERE, "tp_tn_fp_fn.png"), dpi=200)
    plt.close(fig)

    print(f"5-fold accuracy: {acc * 100:.2f}%")
    print(f"TP={tp_sum}  TN={tn_sum}  FP={fp_sum}  FN={fn_sum}")
    print("Mistakes:")
    for i, ti in enumerate(labels):
        for j, pj in enumerate(labels):
            if i != j and cm[i, j]:
                print(f"  {ti} predicted as {pj}: {cm[i, j]}  ({cm_norm[i, j] * 100:.1f}% of {ti})")


if __name__ == "__main__":
    main()
