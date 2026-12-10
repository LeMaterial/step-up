"""Score tmQMg test structures with TMCgen's metrics and ours, on one footing.

TMCgen generates from RDKit-built ligands (``preprocessed_rdlocal``), whose
atoms are in a different order from the ground truth (``preprocessed_gt``) and
whose molecule is not always the same one: xyz2mol_tm sometimes protonates
differently, or binds a ligand to the metal through other atoms. So a generated
structure is matched to the ground truth before it is scored:

- it must be the same molecule, i.e. its ligand graphs (metal bonds left out,
  since those are what TMCgen and RDKit may disagree on) must be isomorphic to
  the true ones with element and hydrogen count as labels;
- among the isomorphisms (symmetry-equivalent atom orders), the heavy-atom one
  with the lowest Kabsch RMSD is used, as symmetry-corrected RMSD does, and the
  hydrogens on each heavy atom are then paired by distance.

Complexes that are not the same molecule are counted and left out.

Commands (run in the tmcgen env, which can read the graphs)::

    # TMCgen's xyzs_gen output -> structures_test.csv in ground-truth atom order
    python scripts/tmcgen/evaluate.py export --generated <log_dir>/xyzs_gen \\
        --out outputs/tmcgen_tmqmg
    # the RDKit starting structures themselves, scored the same way
    python scripts/tmcgen/evaluate.py export --rdkit --out outputs/tmcgen_tmqmg/rdkit
    # metrics of any structures_test.csv (TMCgen's or ReBind's) on a common subset
    python scripts/tmcgen/evaluate.py score --structures <run>/structures_test.csv \\
        --subset outputs/tmcgen_tmqmg/structures_test.csv

``structures_test.csv`` has the columns ``scripts/dump_structures.py`` writes,
so ``scripts/energy_errors.py`` runs on it unchanged, plus ``rmsd_heavy`` and
``rmse_ang``. Metrics:

- ``rmse_ang``: RMSE of the angles subtended at the metal by every pair of
  true ligating atoms (TMCgen SI eq. 9), in radians.
- ``rmsd``: Kabsch RMSD over every atom in the file; ``rmsd_heavy`` over heavy
  atoms only (TMCgen's Table 1 says all-atom, its text says heavy-atom).
- ``d_mae``/``d_rmse``: pairwise-distance errors pooled over every ordered atom
  pair in the split, as ReBind's ``evaluate.py`` does.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)

DATA = Path("/home/gridsan/jtoney/step-up-data")
PROCESSED = DATA / "tmcgen/data/processed/tmqmg"
TEST_IDS = DATA / "tmqmg/complexes-test-split.txt"
TMQMG_CSV = DATA / "tmQMg-complete.csv"
MAX_ISOMORPHISMS = 100_000

COLUMNS = (
    "id", "charge", "spin_multiplicity", "n_atoms", "elements", "xyz_true", "xyz_pred",
    "d_mae", "d_rmse", "rmsd", "rmsd_heavy", "rmse_ang",
)  # fmt: skip
THRESHOLDS = (0.5, 0.4, 0.3, 0.2)

_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg"
).split()


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------


def load_graph(path: Path) -> dict:
    """A TMCgen graph flattened in agent order: elements, coordinates, bonds."""
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    symbols, pos, ligating, bonds, metal = [], [], [], [], None
    for key in data.agent_keys:
        agent = data[key]
        z = agent[key].atomic_numbers.tolist()
        offset = len(symbols)
        if key == "ligand_1":
            metal = offset
        symbols += [_SYMBOLS[int(v) - 1] for v in z]
        pos.append(agent.pos.double().numpy())
        bound = agent.get("mask_bound_atoms", None)
        ligating += bound.tolist() if key != "ligand_1" else [False]
        for s, t in agent[key, "bond", key].edge_index.T.tolist():
            if s < t:
                bonds.append((offset + s, offset + t))
    return {
        "symbols": symbols,
        "pos": np.concatenate(pos),
        "ligating": np.array(ligating, dtype=bool),
        "bonds": bonds,
        "metal": metal,
    }


def _heavy_graph(graph: dict):
    """Heavy atoms labelled (element, attached H), bonds within ligands only."""
    import networkx as nx

    hydrogens: dict[int, list[int]] = {i: [] for i, s in enumerate(graph["symbols"]) if s != "H"}
    loose = [i for i, s in enumerate(graph["symbols"]) if s == "H"]
    G = nx.Graph()
    for i in hydrogens:
        G.add_node(i)
    for s, t in graph["bonds"]:
        hs, ht = graph["symbols"][s] == "H", graph["symbols"][t] == "H"
        if hs and not ht:
            hydrogens[t].append(s)
            loose.remove(s)
        elif ht and not hs:
            hydrogens[s].append(t)
            loose.remove(t)
        elif not hs and not ht:
            G.add_edge(s, t)
    for i in G.nodes:
        G.nodes[i]["label"] = (graph["symbols"][i], len(hydrogens[i]))
    return G, hydrogens, loose


def _kabsch_rotation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rotation taking centred ``p`` onto centred ``q`` (applied as p @ R.T)."""
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def match(gen: dict, ref: dict) -> tuple[np.ndarray, bool] | None:
    """For each reference atom, the generated atom it corresponds to.

    None if the two are not the same molecule. The flag says whether the
    isomorphism search hit MAX_ISOMORPHISMS before finishing.
    """
    from networkx.algorithms import isomorphism
    from scipy.optimize import linear_sum_assignment

    if sorted(gen["symbols"]) != sorted(ref["symbols"]):
        return None
    G_ref, h_ref, loose_ref = _heavy_graph(ref)
    G_gen, h_gen, loose_gen = _heavy_graph(gen)
    matcher = isomorphism.GraphMatcher(
        G_ref, G_gen, node_match=isomorphism.categorical_node_match("label", None)
    )
    if not matcher.is_isomorphic():
        return None

    order = list(G_ref.nodes)
    q = ref["pos"][order]
    q = q - q.mean(axis=0)
    best, best_rmsd, capped = None, math.inf, False
    for n, mapping in enumerate(matcher.isomorphisms_iter()):
        if n >= MAX_ISOMORPHISMS:
            capped = True
            break
        p = gen["pos"][[mapping[i] for i in order]]
        p = p - p.mean(axis=0)
        rmsd = np.sqrt((((p @ _kabsch_rotation(p, q).T) - q) ** 2).sum(axis=1).mean())
        if rmsd < best_rmsd:
            best, best_rmsd = dict(mapping), rmsd

    # Hydrogens: align on the heavy-atom match, then pair each heavy atom's H by distance.
    heavy_ref = np.array(order)
    heavy_gen = np.array([best[i] for i in order])
    p0, q0 = gen["pos"][heavy_gen].mean(axis=0), ref["pos"][heavy_ref].mean(axis=0)
    rot = _kabsch_rotation(gen["pos"][heavy_gen] - p0, ref["pos"][heavy_ref] - q0)
    moved = (gen["pos"] - p0) @ rot.T + q0
    index = np.full(len(ref["symbols"]), -1)
    index[heavy_ref] = heavy_gen
    groups = [(h_ref[i], h_gen[best[i]]) for i in order] + [(loose_ref, loose_gen)]
    for hr, hg in groups:
        if len(hr) != len(hg):
            return None
        if hr:
            cost = np.linalg.norm(ref["pos"][hr][:, None] - moved[hg][None], axis=-1)
            rows, cols = linear_sum_assignment(cost)
            index[np.array(hr)[rows]] = np.array(hg)[cols]
    assert (index >= 0).all() and len(set(index.tolist())) == len(index)
    return index, capped


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def parse_xyz(block: str) -> tuple[list[str], np.ndarray]:
    lines = block.strip("\n").splitlines()
    count = int(lines[0])
    rows = [line.split() for line in lines[2 : 2 + count]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])


def xyz_block(symbols: list[str], pos: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    rows = zip(symbols, pos)  # noqa: B905 - zip(strict=) needs 3.10; the tmcgen env is 3.9
    lines += [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in rows]
    return "\n".join(lines)


def kabsch(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``pred`` rigidly moved onto ``target`` (rotation and translation only)."""
    p, q = pred - pred.mean(axis=0), target - target.mean(axis=0)
    return p @ _kabsch_rotation(p, q).T + target.mean(axis=0)


def kabsch_rmsd(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(((kabsch(pred, target) - target) ** 2).sum(axis=1).mean()))


def pair_angles(pos: np.ndarray, metal: int, ligating: np.ndarray) -> np.ndarray:
    r = pos[ligating] - pos[metal]
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    i, j = np.triu_indices(len(r), k=1)
    return np.arccos(np.clip((r @ r.T)[i, j], -1.0, 1.0))


def rmse_ang(pred: np.ndarray, true: np.ndarray, metal: int, ligating: np.ndarray) -> float:
    if ligating.sum() < 2:
        return math.nan
    diff = pair_angles(pred, metal, ligating) - pair_angles(true, metal, ligating)
    return float(np.sqrt((diff**2).mean()))


def distance_errors(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.abs(
        np.linalg.norm(pred[:, None] - pred[None], axis=-1)
        - np.linalg.norm(true[:, None] - true[None], axis=-1)
    )


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def _export_one(task: tuple) -> tuple[str, list | None, str]:
    cid, gen_path, gt_dir, rd_dir, charge = task
    ref = load_graph(Path(gt_dir) / f"{cid}.pt")
    gen = load_graph(Path(rd_dir) / f"{cid}.pt")
    if gen_path is not None:  # TMCgen output: same atoms and order as its input graph
        symbols, pos = parse_xyz(Path(gen_path).read_text())
        if symbols != gen["symbols"]:
            return cid, None, "output atoms differ from the input graph"
        gen["pos"] = pos
    matched = match(gen, ref)
    if matched is None:
        return cid, None, "not the same molecule as the ground truth"
    index, capped = matched
    symbols, true, pred = ref["symbols"], ref["pos"], gen["pos"][index]
    heavy = np.array([s != "H" for s in symbols])
    delta = distance_errors(pred, true)
    row = [
        cid, charge, 1.0, len(symbols), " ".join(symbols),
        xyz_block(symbols, true, f"{cid} reference"),
        xyz_block(symbols, kabsch(pred, true), f"{cid} predicted"),
        f"{delta.mean():.6f}", f"{np.sqrt((delta**2).mean()):.6f}",
        f"{kabsch_rmsd(pred, true):.6f}", f"{kabsch_rmsd(pred[heavy], true[heavy]):.6f}",
        f"{rmse_ang(pred, true, ref['metal'], ref['ligating']):.6f}",
    ]  # fmt: skip
    return cid, row, "capped" if capped else "ok"


def export(args: argparse.Namespace) -> int:
    with open(TMQMG_CSV, newline="") as handle:
        charge = {row["id"]: float(row["charge"]) for row in csv.DictReader(handle)}
    gt_dir, rd_dir = Path(args.gt_dir), Path(args.rd_dir)
    if args.rdkit:
        ids = [line.strip() for line in open(args.ids) if line.strip()]
        jobs = [(cid, None) for cid in ids if (rd_dir / f"{cid}.pt").exists()]
    else:
        pattern = re.compile(r"^(.+)_(\d+)\.xyz$")
        found = [(pattern.match(p.name), p) for p in sorted(Path(args.generated).glob("*.xyz"))]
        jobs = [(m.group(1), str(p)) for m, p in found if m is not None]
    tasks = [(cid, path, str(gt_dir), str(rd_dir), charge[cid]) for cid, path in jobs]

    out = Path(args.out) / "structures_test.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, list[str]] = {}
    with open(out, "w", newline="") as handle, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for cid, row, status in pool.map(_export_one, tasks, chunksize=4):
            counts.setdefault(status, []).append(cid)
            if row is not None:
                writer.writerow(row)
    report = {k: {"n": len(v), "ids": v} for k, v in counts.items()}
    (out.parent / "export_report.json").write_text(json.dumps(report, indent=2))
    print(f"{len(tasks)} structures -> {out}")
    for status, ids in counts.items():
        print(f"  {status}: {len(ids)}")
    return 0


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------


def _true_metal_and_ligating(symbols: list[str], true: np.ndarray, ref: dict):
    """Metal index and ligating mask of a file, matched to the ground truth by position."""
    m = ref["metal"]
    metals = [i for i, s in enumerate(symbols) if s == ref["symbols"][m]]
    for i in metals:
        shifted = true - true[i]
        dist = np.linalg.norm(shifted[:, None] - ref["pos"][None], axis=-1)
        nearest = dist.argmin(axis=1)
        if dist[np.arange(len(nearest)), nearest].max() < 1e-2:
            if len(set(nearest.tolist())) != len(nearest):
                break
            if any(symbols[a] != ref["symbols"][b] for a, b in enumerate(nearest)):
                break
            return i, ref["ligating"][nearest]
    raise ValueError("atoms do not match the ground-truth graph")


def score(args: argparse.Namespace) -> int:
    gt_dir = Path(args.gt_dir)
    path = Path(args.structures)
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.subset:
        with open(args.subset, newline="") as handle:
            if args.subset.endswith(".csv"):
                subset = {r["id"] for r in csv.DictReader(handle)}
            else:
                subset = {line.strip() for line in handle if line.strip()}
        missing = sorted(subset - {r["id"] for r in rows})
        rows = [r for r in rows if r["id"] in subset]
    else:
        subset, missing = {r["id"] for r in rows}, []

    per, pooled_abs, pooled_sq, pooled_pairs, failed = [], 0.0, 0.0, 0, []
    for row in rows:
        ref = load_graph(gt_dir / f"{row['id']}.pt")
        symbols, true = parse_xyz(row["xyz_true"])
        _, pred = parse_xyz(row["xyz_pred"])
        try:
            metal, ligating = _true_metal_and_ligating(symbols, true, ref)
        except ValueError:
            failed.append(row["id"])
            continue
        heavy = np.array([s != "H" for s in symbols])
        d = distance_errors(pred, true)
        pooled_abs += float(d.sum())
        pooled_sq += float((d**2).sum())
        pooled_pairs += d.size
        per.append({
            "id": row["id"],
            "rmse_ang": rmse_ang(pred, true, metal, ligating),
            "rmsd": kabsch_rmsd(pred, true),
            "rmsd_heavy": kabsch_rmsd(pred[heavy], true[heavy]),
        })  # fmt: skip

    def stats(key: str) -> dict:
        values = [p[key] for p in per if not math.isnan(p[key])]
        return {
            "n": len(values),
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
        }

    angles = [p["rmse_ang"] for p in per if not math.isnan(p["rmse_ang"])]
    summary = {
        "structures": str(path),
        "subset": args.subset,
        "n_subset": len(subset),
        "n_scored": len(per),
        "n_missing_from_file": len(missing),
        "n_unmatched": len(failed),
        "rmse_ang": {
            **stats("rmse_ang"),
            **{f"frac_lt_{t}": sum(a < t for a in angles) / len(angles) for t in THRESHOLDS},
        },
        "rmsd_all_atom": stats("rmsd"),
        "rmsd_heavy_atom": stats("rmsd_heavy"),
        "d_mae": pooled_abs / pooled_pairs,
        "d_rmse": math.sqrt(pooled_sq / pooled_pairs),
    }
    if args.per_complex:
        with open(args.per_complex, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "rmse_ang", "rmsd", "rmsd_heavy"])
            writer.writeheader()
            writer.writerows(per)
    out = Path(args.out) if args.out else path.parent / "eval_tmcgen_metrics.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    for label, ids in (("missing from the file", missing), ("unmatched", failed)):
        if ids:
            print(f"{len(ids)} complexes {label}: {ids[:10]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("export", help="Generated (or RDKit) structures to structures_test.csv")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--generated", help="TMCgen's xyzs_gen directory")
    source.add_argument("--rdkit", action="store_true", help="The RDKit starting structures")
    p.add_argument("--gt-dir", default=str(PROCESSED / "preprocessed_gt"))
    p.add_argument("--rd-dir", default=str(PROCESSED / "preprocessed_rdlocal"))
    p.add_argument("--ids", default=str(TEST_IDS))
    p.add_argument("--out", required=True, help="Directory to write structures_test.csv into")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=export)

    p = sub.add_parser("score", help="Metrics of a structures_test.csv")
    p.add_argument("--structures", required=True)
    p.add_argument(
        "--subset", help="Score only these ids (a .csv with an id column, or one per line)"
    )
    p.add_argument(
        "--gt-dir", default=str(PROCESSED / "preprocessed_gt"), help="With-H ground truth"
    )
    p.add_argument("--out", help="Defaults to eval_tmcgen_metrics.json beside the CSV")
    p.add_argument("--per-complex", help="Also write each complex's metrics to this CSV")
    p.set_defaults(func=score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
