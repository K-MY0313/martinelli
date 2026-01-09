from __future__ import annotations

from pathlib import Path
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


IN_CSV = Path("data/processed/elements_core.csv")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(IN_CSV)

    # ラベル列
    labels = df[["atomic_number", "symbol", "name"]].copy()

    # 特徴量：atomic_number は入れない（番号順クラスタになりやすい）
    # block はカテゴリなので one-hot
    feature_df = df.drop(columns=["atomic_number", "symbol", "name"], errors="ignore")
    feature_df = pd.get_dummies(feature_df, columns=["block"], dummy_na=False)

    # 標準化
    X = StandardScaler().fit_transform(feature_df.values)

    # PCA（可視化・ノイズ抑制用。クラスタ自体はPCA後で）
    pca = PCA(n_components=min(10, X.shape[1]))
    Xp = pca.fit_transform(X)

    # kスキャン（堅実に2〜12）
    best = None
    for k in range(2, 13):
        km = KMeans(n_clusters=k, n_init=50, random_state=42)
        cid = km.fit_predict(Xp)
        score = silhouette_score(Xp, cid)
        if (best is None) or (score > best["sil"]):
            best = {"k": k, "sil": score, "model": km, "cid": cid}

    assert best is not None
    k = best["k"]
    sil = best["sil"]
    cid = best["cid"]

    out = labels.copy()
    out["cluster_id"] = cid

    # クラスタ要約（平均特徴量＋サイズ）
    summary = (
        pd.concat([out[["cluster_id"]], feature_df], axis=1)
        .groupby("cluster_id")
        .agg(["mean", "std", "count"])
    )

    out_csv = OUT_DIR / "elements_core_clusters.csv"
    out.to_csv(out_csv, index=False, encoding="utf-8")

    summary_csv = OUT_DIR / "elements_core_cluster_summary.csv"
    summary.to_csv(summary_csv, encoding="utf-8")

    (OUT_DIR / "elements_core_cluster_metrics.txt").write_text(
        f"best_k={k}\nsilhouette={sil}\n",
        encoding="utf-8"
    )

    print(f"[OK] best_k={k} silhouette={sil:.4f}")
    print(f"[OK] saved: {out_csv}")
    print(f"[OK] saved: {summary_csv}")
    print(f"[OK] saved: {OUT_DIR / 'elements_core_cluster_metrics.txt'}")


if __name__ == "__main__":
    main()
