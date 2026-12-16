from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def plot_performance(results_df, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    for outcome in results_df["outcome"].unique():
        subset = results_df[results_df["outcome"] == outcome]
        trials = sorted(subset["trial"].unique())

        if not trials:
            continue

        fig, axes = plt.subplots(
            1, len(trials),
            figsize=(5 * len(trials), 4),
            sharey=True,
            squeeze=False
        )

        for ax, trial in zip(axes[0], trials):
            trial_data = subset[subset["trial"] == trial]

            for model, group in trial_data.groupby("model"):
                group = group.sort_values("ic_count")
                ax.plot(
                    group["ic_count"],
                    group["mean_score"],
                    marker="o",
                    linestyle="--" if model == "baseline" else "-",
                    label=model
                )

            ax.set_title(f"TRIAL {trial}")
            ax.set_xlabel("# ICs")
            ax.grid(alpha=0.2)
            ax.legend()

        ylabel = "Mean accuracy" if outcome == "sex" else "Mean R²"
        axes[0, 0].set_ylabel(ylabel)
        fig.suptitle(f"{outcome.capitalize()} prediction")
        fig.tight_layout()

        fig.savefig(
            output_dir / f"{outcome}_performance.png",
            dpi=200
        )

        plt.close(fig)

if __name__ == "__main__":
    results = pd.read_csv("results/model_performance.csv")
    plot_performance(results, Path("figures"))