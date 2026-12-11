import argparse
import os

import pandas as pd

VARIANTS = {"": "bb_features.parquet", "_shuffle_district": "bb_features_shuffle_district.parquet",
            "_shuffle_time": "bb_features_shuffle_time.parquet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--macro", default="data/b_macro/macro_features.parquet")
    ap.add_argument("--bb-dir", default="data/beige_book")
    ap.add_argument("--out-dir", default="data/extra_features")
    a = ap.parse_args()
    macro = pd.read_parquet(a.macro)
    os.makedirs(a.out_dir, exist_ok=True)
    for suffix, name in VARIANTS.items():
        bb = pd.read_parquet(os.path.join(a.bb_dir, name))
        out = macro.merge(bb, on=["state", "period"], how="left", validate="one_to_one")
        lost = int(out["bb_housing"].isna().sum() - bb["bb_housing"].isna().sum())
        path = os.path.join(a.out_dir, f"extra_features{suffix}.parquet")
        out.sort_values(["state", "period"]).to_parquet(path, index=False)
        print(f"{path}: {len(out)} rows, {out['period'].min()} to {out['period'].max()}, "
              f"{lost} state-months without Beige Book features, columns {[c for c in out.columns if c not in ('state', 'period')]}")


if __name__ == "__main__":
    main()
