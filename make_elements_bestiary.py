from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

CORE_CSV = Path("data/processed/elements_core.csv")
CLUSTERS_CSV = Path("data/processed/elements_core_clusters.csv")
OUT_DIR = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# クラスタリングに使った特徴（あなたの定義に合わせる）
FEATURE_COLS_NUM = ["period", "atomic_weight", "covalent_radius_pm", "density_g_cm3"]
FEATURE_COLS_CAT = ["block"]


def main():
    core = pd.read_csv(CORE_CSV)
    clusters = pd.read_csv(CLUSTERS_CSV)

    df = core.merge(clusters, on=["atomic_number", "symbol", "name"], how="inner")
    print(df[["atomic_number","symbol","name","cluster_id"]].head())
    assert len(df) == 118, f"expected 118 elements, got {len(df)}"

    # 特徴量行列（再構成して中心距離を計算する）
    feat = df[FEATURE_COLS_NUM + FEATURE_COLS_CAT].copy()
    feat = pd.get_dummies(feat, columns=FEATURE_COLS_CAT, dummy_na=False)

    # 標準化（距離を作るため）
    scaler = StandardScaler()
    X = scaler.fit_transform(feat.values)

    # cluster_id ごとの中心（平均ベクトル）を作って距離で代表を選ぶ
    df["_dist_to_center"] = 0.0
    reps = []

    for cid, g in df.groupby("cluster_id"):
        idx = g.index.to_numpy()
        center = X[idx].mean(axis=0, keepdims=True)
        d = np.linalg.norm(X[idx] - center, axis=1)
        df.loc[idx, "_dist_to_center"] = d

        # 代表元素（中心に近い順）
        top = g.assign(dist_to_center=d).sort_values("dist_to_center").head(5)
        reps.append((cid, top[["atomic_number", "symbol", "name", "period", "block", "dist_to_center"]]))

    # 1) クラスタ内訳（件数・block比率・period分布）
    count = df.groupby("cluster_id").size().rename("count").to_frame()
    block_ratio = (
        df.pivot_table(index="cluster_id", columns="block", values="symbol", aggfunc="count", fill_value=0)
        .div(count["count"], axis=0)
    )
    period_stats = df.groupby("cluster_id")["period"].agg(["min", "median", "max"]).rename(
        columns={"min":"period_min","median":"period_median","max":"period_max"}
    )

    num_stats = df.groupby("cluster_id")[FEATURE_COLS_NUM].agg(["mean", "std"])

    summary = count.join(period_stats).join(block_ratio)
    summary.to_csv(OUT_DIR / "elements_core_cluster_overview.csv", encoding="utf-8")

    num_stats.to_csv(OUT_DIR / "elements_core_cluster_numstats.csv", encoding="utf-8")

    # 2) 代表元素CSV
    reps_rows = []
    for cid, top in reps:
        for rank, row in enumerate(top.itertuples(index=False), start=1):
            reps_rows.append({
                "cluster_id": cid,
                "rank": rank,
                "atomic_number": int(row.atomic_number),
                "symbol": row.symbol,
                "name": row.name,
                "period": int(row.period),
                "block": row.block,
                "dist_to_center": float(row.dist_to_center),
            })
    reps_df = pd.DataFrame(reps_rows)
    reps_df.to_csv(OUT_DIR / "elements_core_cluster_representatives.csv", index=False, encoding="utf-8")

    # 3) Markdown図鑑生成（仮の系統名：Cluster {id}）
    md = []
    md.append("# 元素クラスタ図鑑（Core: period/block/weight/radius/density）\n")

    # 命名ファイルがあれば読み込んで反映
    names_path = OUT_DIR / "cluster_names.json"
    cluster_names = {}
    if names_path.exists():
        cluster_names = json.loads(names_path.read_text(encoding="utf-8"))

    for cid in sorted(df["cluster_id"].unique()):
        name = cluster_names.get(str(cid), f"Cluster {cid}")
        md.append(f"## {name}（cluster_id={cid}）\n")

        md.append(f"- 件数: {int(count.loc[cid, 'count'])}")
        md.append(f"- period: {period_stats.loc[cid, 'period_min']}–{period_stats.loc[cid, 'period_max']}（中央値 {period_stats.loc[cid, 'period_median']}）")

        # block構成
        br = block_ratio.loc[cid]
        blocks = ", ".join([f"{b}:{br[b]:.0%}" for b in br.index if br[b] > 0])
        md.append(f"- block構成: {blocks}\n")

        # 数値の平均±std（読みやすく）
        md.append("**数値特徴（平均±std）**")
        for col in FEATURE_COLS_NUM:
            mean = num_stats.loc[cid, (col, "mean")]
            std = num_stats.loc[cid, (col, "std")]
            md.append(f"- {col}: {mean:.3g} ± {std:.3g}")
        md.append("")

        # 代表元素
        md.append("**代表元素（中心に近い順 Top5）**")
        top5 = reps_df[reps_df["cluster_id"] == cid].sort_values("rank")
        for r in top5.itertuples(index=False):
            md.append(f"- #{r.rank}: {r.symbol} ({r.name}, Z={r.atomic_number}, period={r.period}, block={r.block})")
        md.append("")

    (OUT_DIR / "bestiary_elements_core.md").write_text("\n".join(md), encoding="utf-8")

    print("[OK] saved:")
    print(" - reports/elements_core_cluster_overview.csv")
    print(" - reports/elements_core_cluster_numstats.csv")
    print(" - reports/elements_core_cluster_representatives.csv")
    print(" - reports/bestiary_elements_core.md")


if __name__ == "__main__":
    main()
