from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from mendeleev import element


@dataclass
class ElementRow:
    atomic_number: int
    symbol: str
    name: str

    group_id: Optional[int]
    period: Optional[int]
    block: Optional[str]

    atomic_weight: Optional[float]         # u
    electronegativity_pauling: Optional[float]
    covalent_radius_pm: Optional[float]    # pm (if available)
    vdw_radius_pm: Optional[float]         # pm (if available)

    melting_point_k: Optional[float]       # K
    boiling_point_k: Optional[float]       # K
    density_g_cm3: Optional[float]         # g/cm^3

    electron_affinity_ev: Optional[float]  # eV
    ionization_energy_1_ev: Optional[float]# eV (1st IE)

    # 追加で後から使いたくなりやすいメタ
    category: Optional[str]                # metal/nonmetal/metalloid... など（取れれば）


def _to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        return float(x)
    except Exception:
        return None


def _safe_get(obj: Any, attr: str, default: Any = None) -> Any:
    # mendeleev のバージョンや要素によって無い属性があるので安全に取る
    return getattr(obj, attr, default)



def _pick_radius_pm(eobj: Any, attr: str) -> Optional[float]:
    """
    mendeleev の radius 系は dict / object / float など揺れることがあるので、
    代表値っぽいものを拾う（無ければ None）
    """
    v = _safe_get(eobj, attr)
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return _to_float(v)
    if isinstance(v, dict):
        # よくあるキー候補を優先順で拾う
        for k in ("covalent", "vdw", "alvarez", "bragg", "pitzer", "value"):
            if k in v:
                return _to_float(v.get(k))
        # 最初の値
        for _, vv in v.items():
            return _to_float(vv)
        return None
    # それ以外（オブジェクト等）
    for k in ("value", "covalent", "vdw"):
        vv = getattr(v, k, None)
        if vv is not None:
            return _to_float(vv)
    return None


def build_table() -> pd.DataFrame:
    rows: list[Dict[str, Any]] = []
    for Z in range(1, 119):  # 1..118
        e = element(Z)

        row = ElementRow(
            atomic_number=int(_safe_get(e, "atomic_number") or Z),
            symbol=str(_safe_get(e, "symbol") or ""),
            name=str(_safe_get(e, "name") or ""),

            group_id=_safe_get(e, "group_id"),
            period=_safe_get(e, "period"),
            block=_safe_get(e, "block"),

            atomic_weight=_to_float(_safe_get(e, "atomic_weight")),
            electronegativity_pauling=_to_float(_safe_get(e, "en_pauling")),

            covalent_radius_pm=_pick_radius_pm(e, "covalent_radius"),
            vdw_radius_pm=_pick_radius_pm(e, "vdw_radius"),

            melting_point_k=_to_float(_safe_get(e, "melting_point")),
            boiling_point_k=_to_float(_safe_get(e, "boiling_point")),
            density_g_cm3=_to_float(_safe_get(e, "density")),

            electron_affinity_ev=_to_float(_safe_get(e, "electron_affinity")),
            ionization_energy_1_ev=_to_float(_safe_get(e, "ionenergies", {}).get(1) if isinstance(_safe_get(e, "ionenergies"), dict) else None),

            category=str(_safe_get(e, "category")) if _safe_get(e, "category") is not None else None,
        )

        rows.append(asdict(row))

    df = pd.DataFrame(rows)

    # 最低限の整形（型・空文字など）
    df["symbol"] = df["symbol"].astype(str)
    df["name"] = df["name"].astype(str)
    df = df.replace({"": None})

    # 並び順（周期表っぽく）
    df = df.sort_values("atomic_number").reset_index(drop=True)
    return df


def main() -> None:
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)

    df = build_table()

    # 欠損率のログ（後で列を切る判断に使う）
    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    (out / "periodic_table_missing_report.csv").write_text(
        missing.to_frame("missing_percent").to_csv(index=True),
        encoding="utf-8"
    )

    df.to_csv(out / "periodic_table_mendeleev.csv", index=False, encoding="utf-8")
    print(f"[OK] saved: {out / 'periodic_table_mendeleev.csv'}")
    print(f"[OK] saved: {out / 'periodic_table_missing_report.csv'}")


if __name__ == "__main__":
    main()
