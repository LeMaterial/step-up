"""Similarity ("spectral") train/val/test split with SpectralScore.

The calls are those of BOSTMC's datasets/filtered/splits/spectral/split_data.py;
only the input file and columns change. Run in the SpectralScore conda env:

    python scripts/spectral_split.py --csv qm9-rebind.csv --mol-column sdf \
        --label-column mol_id --filetype .sdf --title QM9 --out-dir qm9/splits/spectral
    python scripts/spectral_split.py --csv tmQMg-complete.csv --mol-column xyz \
        --label-column id --filetype .xyz --title tmQMg --out-dir tmqmg/splits/spectral \
        --keep-ids complexes-train.txt complexes-val-split.txt complexes-test-split.txt
"""

import argparse
from pathlib import Path

import pandas as pd
from spectralscore import similarity

RANDOM_SEED = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--mol-column", required=True)
    parser.add_argument("--label-column", required=True)
    parser.add_argument("--filetype", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--keep-ids", nargs="+", help="ID lists; only rows listed are split")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    mol_path = args.csv
    if args.keep_ids:
        keep = {line.strip() for f in args.keep_ids for line in open(f) if line.strip()}
        data = pd.read_csv(args.csv, usecols=[args.label_column, args.mol_column])
        data = data[data[args.label_column].astype(str).isin(keep)]
        assert len(data) == len(keep), (len(data), len(keep))
        mol_path = str(out / "input.csv")
        data.to_csv(mol_path, index=False)

    # get spectral fingerprints
    mol_ids, spectra, _similarity_matrix, _sample_idx = similarity.similarity_score(
        mol_path=mol_path,
        filetype=args.filetype,
        readstring=True,
        mol_column=args.mol_column,
        label_column=args.label_column,
        scope="3D",
        title=args.title,
        n_eigs=16,
        normalize=True,
        show_plot=False,
        large=True,
    )

    # cluster according to spectral similarity
    _summary, cluster_labels, _centers, _centroids = similarity.similarity_stats(
        mol_ids=mol_ids,
        spectra=spectra,
        n_clusters=None,
        random_state=RANDOM_SEED,
        show_plot=False,
        large=True,
    )

    # split into training, validation, and test sets
    spectral_splits = similarity.similarity_splits(
        mol_ids=mol_ids,
        cluster_labels=cluster_labels,
        split_sizes=(0.8, 0.1, 0.1),
        random_state=RANDOM_SEED,
    )

    # save data
    data = pd.read_csv(mol_path, usecols=[args.label_column])
    data["cluster"] = cluster_labels
    data["split"] = ""
    for split_type in ["train", "val", "test"]:
        indices = spectral_splits[split_type]["indices"]
        split = data.iloc[indices]
        assert len(split) == len(indices)
        print(f"Size of {split_type} set: {len(split)}")
        split[args.label_column].to_csv(out / f"{split_type}-spectral.csv", index=False)
        data.loc[data.index[indices], "split"] = split_type
    data.to_csv(out / "clusters.csv", index=False)


if __name__ == "__main__":
    main()
