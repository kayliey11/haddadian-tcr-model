import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler

output_root = "./features-to-efficacy/crossns_top6"
os.makedirs(output_root, exist_ok=True)

# ns_sources = ["50","60","70","80","90","100"]
ns_sources = ["50","60","70","80","90"] 
ns_configs = {
    "75ns": {"pattern": "./mappings/75ns/tally_combined_{p}.csv"},
    "150ns": {"pattern": "./mappings/150ns/tally_combined_{p}.csv"},
    "200ns": {"pattern": "./mappings/200ns/tally_merged_{p}.csv"},
}

feature_cols = [
    # "TCRα_p_Contact", # 8th
    # "TCRβ_p_Contact", # 15th
    # "TCRα_MHC_Contact", # 14th
    # "TCRβ_MHC_Contact", # 11th
    "MHCα_p_Contact", # 5th
    # "MHCβ_p_Contact", # 9th

    "TCRα_p_Correlation", # 1st
    "TCRβ_p_Correlation", # 3rd
    # "TCRα_MHC_Correlation", # 13th
    # "TCRβ_MHC_Correlation", # 10th
    "MHCα_p_Correlation", # 2nd
    "MHCβ_p_Correlation", # 4th

    # "TCRα_p_Hbond", # 7th
    # "TCRβ_p_Hbond", # 16th
    "TCRα_MHC_Hbond", # 6th
    # "TCRβ_MHC_Hbond", # 12th
    # "MHCα_p_Hbond", # 17th
    # "MHCβ_p_Hbond" # 18th
]

cb = sns.color_palette("colorblind", n_colors=8)
palette = {0: cb[7], 1: cb[1], 2: cb[0]}

def load_ns_df(ns_key):
    paths = {str(p): ns_configs[ns_key]["pattern"].format(p=p) for p in [50,60,70,80,90,100]}
    df = pd.concat([pd.read_csv(path).assign(source=k) for k, path in paths.items()], ignore_index=True)
    df["label"] = df["TCR"].apply(lambda x: 2 if "**" in x else (1 if "*" in x else 0))
    return df

def train_model(train_df):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols])
    y_train = train_df["label"].values
    model = XGBClassifier(
        objective="multi:softprob",
        learning_rate=0.052,
        n_estimators=717,
        max_depth=2,
        subsample=1,
        colsample_bytree=0.93,
        min_child_weight=1,
        gamma=0,
        reg_alpha=0,
        reg_lambda=7.84,
        eval_metric="mlogloss"
    )
    model.fit(X_train, y_train)
    return model, scaler

def stacked_bar(ax, df, title):
    bar_bottom = np.zeros(len(df))
    for prob_col, color, label in zip(
        ["prob_effective","prob_mixed","prob_ineffective"],
        [palette[2],palette[1],palette[0]],
        ["Effective","Mixed","Ineffective"]
    ):
        bars = ax.bar(df.index, df[prob_col], bottom=bar_bottom, color=color, label=label)
        for rect, height in zip(bars, df[prob_col]):
            if height >= 0.05:
                ax.text(rect.get_x() + rect.get_width()/2, rect.get_y() + rect.get_height()/2, f"{height:.2f}", ha="center", va="center", fontsize=12, color="black")
        bar_bottom += df[prob_col].values
    ax.set_xticks(df.index)
    ax.set_xticklabels(df["TCR"], rotation=0, fontsize=12)
    for lbl in ax.get_xticklabels():
        txt = lbl.get_text()
        if txt == "7_1GLY":
            lbl.set_color(cb[3]); lbl.set_fontweight("bold")
        elif txt == "7":
            lbl.set_color(cb[0]); lbl.set_fontweight("bold")
    ax.set_title(title, fontsize=16)
    ax.set_ylabel("Class Probability")
    ax.set_ylim(0, 1.1)

def eval_and_save(model, scaler, test_df, outdir, title_prefix):
    os.makedirs(outdir, exist_ok=True)
    X = scaler.transform(test_df[feature_cols])
    test_df = test_df.copy()
    proba_all = model.predict_proba(X)
    class_idx = model.classes_.tolist()
    test_df["prob_ineffective"] = proba_all[:, class_idx.index(0)] if 0 in class_idx else 0
    test_df["prob_mixed"] = proba_all[:, class_idx.index(1)] if 1 in class_idx else 0
    test_df["prob_effective"] = proba_all[:, class_idx.index(2)] if 2 in class_idx else 0
    all_test_preds = []
    for test_source in ns_sources:
        tdf = test_df[test_df["source"] == test_source].copy()
        sorted_df = tdf.sort_values("prob_effective", ascending=False).reset_index(drop=True)
        all_test_preds.append(sorted_df[["TCR","prob_ineffective","prob_mixed","prob_effective"]].copy())
        fig, ax = plt.subplots(figsize=(14, 8))
        stacked_bar(ax, sorted_df.assign(TCR=sorted_df["TCR"]), f"{title_prefix} {test_source}")
        ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(f"{outdir}/prediction_plot_test_{test_source}.png", dpi=300)
        plt.close()
        sorted_df[["TCR","prob_ineffective","prob_mixed","prob_effective"]].to_csv(
            f"{outdir}/predictions_test_{test_source}.csv", index=False
        )
    df_avg = pd.concat(all_test_preds).groupby("TCR").mean().reset_index()
    df_avg = df_avg.sort_values("prob_effective", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    stacked_bar(ax, df_avg.assign(TCR=df_avg["TCR"]), f"Average Prediction ({title_prefix})")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(f"{outdir}/prediction_plot_average.png", dpi=300)
    plt.close()
    df_avg.to_csv(f"{outdir}/predictions_average.csv", index=False)
    return df_avg

def concat_vertical_average_plots(train_ns, avg_plot_paths, outdir):
    from PIL import Image
    imgs = [Image.open(p) for p in avg_plot_paths if os.path.exists(p)]
    if not imgs:
        return
    widths = [img.width for img in imgs]
    heights = [img.height for img in imgs]
    canvas = Image.new("RGB", (max(widths), sum(heights)), (255, 255, 255))
    y = 0
    for img in imgs:
        canvas.paste(img, (0, y))
        y += img.height
    os.makedirs(outdir, exist_ok=True)
    canvas.save(f"{outdir}/average_plots_concatenated_train_{train_ns}.png")

def combined_averages_plot(train_ns, avg_dfs, avg_labels, outdir):
    os.makedirs(outdir, exist_ok=True)
    parts = []
    for df, lbl in zip(avg_dfs, avg_labels):
        tmp = df.copy()
        tmp["TCR_run"] = tmp["TCR"].astype(str) + f" ({lbl})"
        parts.append(tmp[["TCR_run","TCR","prob_ineffective","prob_mixed","prob_effective"]])
    df_all = pd.concat(parts, ignore_index=True)
    df_all = df_all.sort_values("prob_effective", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(16, max(8, int(0.45*len(df_all))+2)))
    bar_bottom = np.zeros(len(df_all))
    for prob_col, color, label in zip(
        ["prob_effective","prob_mixed","prob_ineffective"],
        [palette[2],palette[1],palette[0]],
        ["Effective","Mixed","Ineffective"]
    ):
        bars = ax.bar(df_all.index, df_all[prob_col], bottom=bar_bottom, color=color, label=label)
        for rect, height in zip(bars, df_all[prob_col]):
            if height >= 0.05:
                ax.text(rect.get_x() + rect.get_width()/2, rect.get_y() + rect.get_height()/2, f"{height:.2f}", ha="center", va="center", fontsize=10, color="black")
        bar_bottom += df_all[prob_col].values
    ax.set_xticks(df_all.index)
    ax.set_xticklabels(df_all["TCR_run"], rotation=90, fontsize=9)
    for i, lbl in enumerate(ax.get_xticklabels()):
        raw_tcr = df_all.loc[i, "TCR"]
        if raw_tcr == "7_1GLY":
            lbl.set_color(cb[3]); lbl.set_fontweight("bold")
        elif raw_tcr == "7":
            lbl.set_color(cb[0]); lbl.set_fontweight("bold")
    ax.set_title(f"Combined Averages (Train {train_ns})", fontsize=16)
    ax.set_ylabel("Class Probability")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(f"{outdir}/combined_averages_train_{train_ns}.png", dpi=300)
    plt.close()
    df_all.to_csv(f"{outdir}/combined_averages_train_{train_ns}.csv", index=False)

def averaged_over_tests_plot(train_ns, avg_dfs, outdir):
    os.makedirs(outdir, exist_ok=True)
    df = pd.concat(avg_dfs, ignore_index=True)
    df_mean = df.groupby("TCR")[["prob_ineffective","prob_mixed","prob_effective"]].mean().reset_index()
    df_mean = df_mean.sort_values("prob_effective", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    bar_bottom = np.zeros(len(df_mean))
    for prob_col, color, label in zip(
        ["prob_effective","prob_mixed","prob_ineffective"],
        [palette[2],palette[1],palette[0]],
        ["Effective","Mixed","Ineffective"]
    ):
        bars = ax.bar(df_mean.index, df_mean[prob_col], bottom=bar_bottom, color=color, label=label)
        for rect, height in zip(bars, df_mean[prob_col]):
            if height >= 0.05:
                ax.text(rect.get_x() + rect.get_width()/2, rect.get_y() + rect.get_height()/2, f"{height:.2f}", ha="center", va="center", fontsize=12, color="black")
        bar_bottom += df_mean[prob_col].values
    ax.set_xticks(df_mean.index)
    ax.set_xticklabels(df_mean["TCR"], rotation=0, fontsize=12)
    for lbl in ax.get_xticklabels():
        txt = lbl.get_text()
        if txt == "7_1GLY":
            lbl.set_color(cb[3]); lbl.set_fontweight("bold")
        elif txt == "7":
            lbl.set_color(cb[0]); lbl.set_fontweight("bold")
    ax.set_title(f"Mean Across Test NS Averages (Train {train_ns})", fontsize=16)
    ax.set_ylabel("Class Probability")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(f"{outdir}/averaged_over_tests_train_{train_ns}.png", dpi=300)
    plt.close()
    df_mean.to_csv(f"{outdir}/averaged_over_tests_train_{train_ns}.csv", index=False)

def run_cross_ns():
    for train_ns in ns_configs.keys():
        train_df = load_ns_df(train_ns)
        model, scaler = train_model(train_df)
        avg_plot_paths = []
        avg_dfs = []
        avg_labels = []
        for test_ns in ns_configs.keys():
            if test_ns == train_ns:
                continue
            test_df = load_ns_df(test_ns)
            outdir = f"{output_root}/train_{train_ns}/test_{test_ns}"
            title_prefix = f"Train {train_ns} → Test {test_ns}"
            df_avg = eval_and_save(model, scaler, test_df, outdir, title_prefix)
            avg_plot_paths.append(f"{outdir}/prediction_plot_average.png")
            avg_dfs.append(df_avg)
            avg_labels.append(test_ns)
        summary_dir = f"{output_root}/train_{train_ns}/summaries"
        concat_vertical_average_plots(train_ns, avg_plot_paths, summary_dir)
        combined_averages_plot(train_ns, avg_dfs, avg_labels, summary_dir)
        averaged_over_tests_plot(train_ns, avg_dfs, summary_dir)

run_cross_ns()