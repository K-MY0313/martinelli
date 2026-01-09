from __future__ import annotations

from pathlib import Path
import pandas as pd


IN_CSV = Path("data/processed/periodic_table_mendeleev.csv")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COLS = ["atomic_number", "symbol", "name"]
# 特徴量として使いたい候補（ここから欠損ゼロのみを自動採用）
FEATURE_CANDIDATES = [
    "period",
    "block",
    "atomic_weight",
    "covalent_radius_pm",
    "density_g_cm3",
]


def main() -> None:
    df = pd.read_csv(IN_CSV)

    # 欠損ゼロ列を自動抽出
    no_missing_cols = [c for c in df.columns if df[c].isna().sum() == 0]

    # ラベルは確保（欠損ゼロのはずだが念のため）
    label_cols = [c for c in LABEL_COLS if c in df.columns]

    # まずは候補列の中で欠損ゼロのものだけを特徴量に採用
    core_feature_cols = [c for c in FEATURE_CANDIDATES if c in no_missing_cols]

    core_cols = label_cols + core_feature_cols
    core_df = df[core_cols].copy().sort_values("atomic_number").reset_index(drop=True)

    # レポート
    report = {
        "no_missing_cols_all": no_missing_cols,
        "core_cols_used": core_cols,
        "core_feature_cols_used": core_feature_cols,
        "n_elements": len(core_df),
    }
    (OUT_DIR / "elements_core_report.txt").write_text(
        "\n".join([
            f"n_elements={report['n_elements']}",
            "core_cols_used=" + ", ".join(report["core_cols_used"]),
            "core_feature_cols_used=" + ", ".join(report["core_feature_cols_used"]),
            "",
            "no_missing_cols_all=" + ", ".join(report["no_missing_cols_all"]),
        ]),
        encoding="utf-8"
    )

    out_csv = OUT_DIR / "elements_core.csv"
    core_df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"[OK] saved: {out_csv}")
    print(f"[OK] saved: {OUT_DIR / 'elements_core_report.txt'}")


if __name__ == "__main__":
    main()
