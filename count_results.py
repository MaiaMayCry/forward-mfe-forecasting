import matplotlib.pyplot as plt
import numpy as np
import logging
from collections import Counter
from collections import defaultdict

log = logging.getLogger(__name__)

def get_model_stats(fold_results):
    """Aggregate per-model statistics from fold results."""
    stats = defaultdict(lambda: {"count": 0, "maes": [], "model": None})
    
    for fold in fold_results:
        name = fold["best_model"]
        stats[name]["count"] += 1
        stats[name]["maes"].append(fold["val_mae"])
        if stats[name]["model"] is None:
            stats[name]["model"] = fold.get("model")
    
    return dict(stats)


def plot_results(fold_results, save_path="plots/walk_forward_summary.png"):
    """Plot model and feature selection frequency across folds."""
    n_folds = len(fold_results)

    # --- Model frequency ---
    model_stats = get_model_stats(fold_results)
    model_counts = Counter({k: v["count"] for k, v in model_stats.items()})
    models, counts = zip(*model_counts.most_common())

    # --- Feature frequency ---
    feature_counts = Counter()
    for fold in fold_results:
        feature_counts.update(fold["features"])
    feats, freqs = zip(*feature_counts.most_common())

    # --- MAE per fold ---
    folds = [fold["fold"] for fold in fold_results]
    val_maes = [fold["val_mae"] for fold in fold_results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Left: model frequency
    axes[0].bar(models, counts, color="steelblue")
    axes[0].set_title("Best Model Selection Frequency")
    axes[0].set_ylabel("Number of folds")
    axes[0].tick_params(axis="x", rotation=45)

    # Middle: feature frequency
    axes[1].barh(feats[::-1], freqs[::-1], color="darkgreen")
    axes[1].set_title(f"Feature Selection Frequency")
    axes[1].set_xlabel("Number of folds")

    # Right: MAE per fold
    x = np.arange(n_folds)
    width = 0.35
    bars = axes[2].bar(x - width/2, val_maes, width, label="Val MAE", color="orange")
    axes[2].set_title("MAE per Fold")
    axes[2].set_ylabel("MAE")
    axes[2].set_xlabel("Fold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(folds)
    axes[2].legend()

    # Print actual MAE value above each bar
    for bar, mae in zip(bars, val_maes):
        height = bar.get_height()
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{mae:.5f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nPlot saved to: {save_path}")
    plt.show()


def get_champion(fold_results):
    """select model with highest count and tiebreak with lowest average mae"""
    model_stats = get_model_stats(fold_results)
    n_folds = len(fold_results)
    
    champion_name = None
    champion_count = -1
    champion_avg_mae = float("inf")
    champion_model = None
    
    for name, stats in model_stats.items():
        count = stats["count"]
        avg_mae = sum(stats["maes"]) / len(stats["maes"])
        # log each model's stats
        log.info(
            f"  {name:<20s}: {count}/{n_folds} folds, "
            f"avg val MAE {avg_mae:.6f}"
        )
        # compare model counts and keep the most used
        if count > champion_count or (count == champion_count and avg_mae < champion_avg_mae):
            champion_name = name
            champion_count = count
            champion_avg_mae = avg_mae
            champion_model = stats["model"]
    # log final results
    log.info(
        f"Champion: {champion_name} "
        f"({champion_count}/{n_folds} folds, "
        f"avg val MAE {champion_avg_mae:.6f})"
    )
    return champion_name, champion_model

def get_features(fold_results, threshold=0.8):
    """Return features that appear in at least `threshold` proportion of folds"""
    n_folds = len(fold_results)
    min_count = threshold * n_folds
    
    feature_counts = Counter()
    for fold in fold_results:
        feature_counts.update(fold["features"])
    
    stable = [f for f, c in feature_counts.items() if c >= min_count]
    # log final results
    log.info(
        f"Stable features: {len(stable)}/{len(feature_counts)} features "
        f"appearing in >= {threshold:.0%} of folds"
    )
    return sorted(stable, key=lambda x: feature_counts[x], reverse=True)

if __name__ == "__main__":
    fold_results = [
        {'fold': 1, 'best_model': 'ExtraTrees', 'val_mae': 0.011610225863214271, 'n_features': 10, 'features': ['RSI_9', 'RSI_14_below_30', 'Close_to_EMA_26', 'SMA_9_to_SMA_26', 'LogReturns_5', 'MACD_signal_relative', 'RSI_14_change', 'RSI_14_above_70', 'Low_log_diff', 'MACD_slope'], 'baselines': {'zero_return': 0.014919123260074054, 'mean_target': 0.009307381015911456, 'median_target': 0.009138634158122258}},
        {'fold': 2, 'best_model': 'ExtraTrees', 'val_mae': 0.007926631237552145, 'n_features': 9, 'features': ['RSI_14_below_30', 'Close_to_EMA_26', 'RSI_9', 'MACD_signal_relative', 'LogReturns_5', 'SMA_9_to_SMA_26', 'RSI_14_change', 'Body_relative', 'MACD_slope'], 'baselines': {'zero_return': 0.020496333660766503, 'mean_target': 0.01232916147066733, 'median_target': 0.013184465158777404}},
        {'fold': 3, 'best_model': 'Ridge', 'val_mae': 0.011440931362361788, 'n_features': 19, 'features': ['Close_to_EMA_9', 'MACD_slope', 'Close_to_EMA_26', 'MACD_histogram_relative', 'MACD_signal_relative', 'RSI_9', 'SMA_9_to_SMA_26', 'Range_relative', 'LogReturns_5', 'High_log_diff', 'RSI_14_change', 'RSI_14_below_30', 'Low_log_diff', 'RSI_5', 'PctReturn_15', 'Body_relative', 'LogReturns_3', 'Open_log_diff', 'RSI_14_above_70'], 'baselines': {'zero_return': 0.014099819848512862, 'mean_target': 0.008236879631952439, 'median_target': 0.008061498896310222}},
        {'fold': 4, 'best_model': 'ElasticNet', 'val_mae': 0.008867315297917048, 'n_features': 8, 'features': ['Range_relative', 'High_log_diff', 'SMA_9_to_SMA_26', 'RSI_9', 'Low_log_diff', 'MACD_signal_relative', 'RSI_14_below_30', 'Body_relative'], 'baselines': {'zero_return': 0.014764342905559705, 'mean_target': 0.009059848223048898, 'median_target': 0.00889831603946395}},
        {'fold': 5, 'best_model': 'ExtraTrees', 'val_mae': 0.008297386221430298, 'n_features': 16, 'features': ['Close_to_EMA_26', 'LogReturns_5', 'EMA_9_to_EMA_26', 'RSI_14_below_30', 'MACD_signal_relative', 'RSI_9', 'SMA_9_to_SMA_26', 'Range_relative', 'MACD_slope', 'PctReturn_15', 'Close_to_EMA_9', 'Open_log_diff', 'RSI_14_change', 'High_log_diff', 'Body_relative', 'Low_log_diff'], 'baselines': {'zero_return': 0.012455338819178293, 'mean_target': 0.007968990904578624, 'median_target': 0.007235918369203205}},
    ]

    #counter(fold_results)
    plot_results(fold_results)
    get_champion(fold_results)