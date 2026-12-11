"""Hydrogen-free copies of TMCgen's preprocessed tmQMg graphs.

TMCgen's graphs come from tmQMg ``.gml`` files we do not have, so each released
graph is turned back into the networkx complex their ``preprocess.py`` starts
from (atoms, bond orders, metal-ligand bonds, coordinates), the hydrogens are
removed, and their own preprocessing functions are run on what is left:
features (``featurize_mol``, so degree and implicit valence see the H-free
graph), ligand splitting, anchor choice, first-ligand choice and torsion masks.
Ligands left without a metal-bound atom (hydrides) are dropped, as their
pipeline drops any fragment not bound to the metal.

``--check`` rebuilds graphs *with* hydrogens instead and compares them with the
released files, which shows the reconstruction loses nothing.

Run in the tmcgen env::

    python scripts/tmcgen/build_noh.py --src <dir>/preprocessed_gt --dst <dir>/preprocessed_gt_noh
    python scripts/tmcgen/build_noh.py --src <dir>/preprocessed_gt --check --limit 500
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TMCGEN = Path(__file__).resolve().parents[2] / "external" / "TMCgen"
sys.path.insert(0, str(TMCGEN))

import networkx as nx  # noqa: E402
import torch  # noqa: E402
from rdkit import Chem  # noqa: E402
from tmcgen.data.featurize import featurize_mol  # noqa: E402
from tmcgen.data.tmqmg import preprocess as pp  # noqa: E402
from tmcgen.data.tmqmg.graph import (  # noqa: E402
    clean_and_reorder_graphs,
    disconnect_metal_node,
    extract_subgraphs,
    find_metal_node,
    translate_atoms_to_metal_center,
)
from tmcgen.data.tmqmg.utils import (  # noqa: E402
    choose_ligand,
    convert_nx_to_rdkit,
    move_chosen_ligand_to_first_position,
)

PT = Chem.GetPeriodicTable()


def complex_graph(data) -> nx.Graph:
    """The networkx complex preprocess.py builds from a .gml, recovered from a graph."""
    G = nx.Graph()
    offset, metal, bound = 0, None, []
    for key in data.agent_keys:
        agent = data[key]
        z = agent[key].atomic_numbers.tolist()
        x, pos = agent.x, agent.pos_bound
        mask = agent.get("mask_bound_atoms", None)
        for a, number in enumerate(z):
            G.add_node(
                offset + a,
                feature_atomic_number=int(number),
                node_label=PT.GetElementSymbol(int(number)),
                node_position=pos[a].tolist(),
                feature_covalent_radius=float(x[a, 12]),
                feature_electronegativity=float(x[a, 13]),
            )
            if key != "ligand_1" and mask is not None and bool(mask[a]):
                bound.append(offset + a)
        if key == "ligand_1":
            metal = offset
        edges = agent[key, "bond", key]
        index, attr = edges.edge_index, edges.edge_attr
        for e in range(0, index.shape[1], 2):
            order = int(attr[e].argmax()) + 1  # one-hot single/double/triple
            G.add_edge(offset + int(index[0, e]), offset + int(index[1, e]),
                       feature_wiberg_bond_order_int=order)  # fmt: skip
        offset += len(z)
    for node in bound:
        G.add_edge(metal, node, feature_wiberg_bond_order_int=1)
    G.graph["meta_data"] = {"metal_center_element": G.nodes[metal]["node_label"]}
    _fit_metal_bond_orders(G, data, metal, bound)
    return G


# featurize_mol's implicit-valence one-hot: its output starts with element (7),
# aromatic (1), degree (8), hybridization (6), then implicit valence 0..6 plus an
# "other" slot (8); every one_k_encoding has that extra slot. The stored x puts
# 14 more columns in front.
_IMPLICIT_VALENCE = slice(22, 30)


def _implicit_valence(features: torch.Tensor) -> torch.Tensor:
    return features[:, _IMPLICIT_VALENCE].argmax(dim=1)  # 7 means "other"


def _fit_metal_bond_orders(G: nx.Graph, data, metal: int, bound: list[int]) -> None:
    """Metal-donor bond orders, read back from the donors' implicit valence.

    The graphs keep no metal bonds, but the features were computed with them:
    an M=O oxo or M=C carbene donor has one less implicit valence than it would
    with a single bond, so the difference gives the order.
    """
    released = torch.cat([data[key].x for key in data.agent_keys])
    rebuilt = featurize_mol(convert_nx_to_rdkit(G), None).x
    want, have = _implicit_valence(released[:, 14:]), _implicit_valence(rebuilt)
    for node in bound:
        extra = int(have[node] - want[node])
        if 0 < extra <= 2 and int(want[node]) < 7:
            G.edges[metal, node]["feature_wiberg_bond_order_int"] = 1 + extra


def preprocess(G: nx.Graph):
    """preprocess.process_graph_file from the point it has the networkx graph."""
    mol = convert_nx_to_rdkit(G)
    features = featurize_mol(mol, None)
    for i, node in enumerate(G.nodes):
        G.nodes[node]["featurized_x"] = features.x[i].tolist()
    node_to_remove, metal_position = find_metal_node(
        G, G.graph["meta_data"]["metal_center_element"]
    )
    translate_atoms_to_metal_center(G, metal_position)
    disconnect_metal_node(G, node_to_remove)
    graphs = clean_and_reorder_graphs(extract_subgraphs(G, node_to_remove), node_to_remove)
    pp.apply_sphere_diffusion(graphs)
    ligand = choose_ligand(graphs[:-1])
    if ligand:
        move_chosen_ligand_to_first_position(ligand, graphs)
    if len(graphs) == 1:
        return None
    return pp.prepare_hetero_data(graphs, G)


def strip_hydrogens(G: nx.Graph) -> nx.Graph:
    G = G.copy()
    G.remove_nodes_from([n for n, d in G.nodes(data=True) if d["feature_atomic_number"] == 1])
    return G


def _torsions(agent, key) -> set:
    index = agent[key, "bond", key].edge_index
    rows = iter(agent.mask_rotate_part_rig.tolist())
    out = set()
    for e, flag in enumerate(agent.edge_mask_part_rig.tolist()):
        if flag:
            moved = frozenset(i for i, m in enumerate(next(rows)) if m)
            out.add((int(index[0, e]), int(index[1, e]), moved))
    return out


_ANCHOR_COL = 10
# Ring-size flags and ring counts (featurize_mol columns 34..44): which smallest
# rings RDKit picks through the metal also depends on atom order.
_RING_COLS = list(range(14 + 34, 14 + 45))


def _match_by_position(p, q) -> torch.Tensor | None:
    dist = torch.cdist(p.pos.double(), q.pos.double())
    idx = dist.argmin(dim=1)
    if dist.min(dim=1).values.max() > 1e-4 or len(set(idx.tolist())) != len(idx):
        return None
    return idx


def _anchor_problem(p, q, idx) -> str | None:
    """None if the anchors agree, "tie" if they differ between equidistant donors."""
    if torch.equal(p.anchor_mask, q.anchor_mask[idx]):
        # The rigid core is built around the anchor, so it is only comparable here.
        same_core = torch.equal(p.mask_core_rigid, q.mask_core_rigid[idx])
        return None if same_core else "mask_core_rigid"
    r = p.pos[p.mask_bound_atoms].double()
    gap = (r - r.mean(dim=0)).norm(dim=1)
    return "tie" if (gap - gap.min() < 1e-4).sum() >= 2 else "anchor"


def _agent_problem(p, q, key: str, notes: list[str]) -> str | None:
    if sorted(p[key].atomic_numbers.tolist()) != sorted(q[key].atomic_numbers.tolist()):
        return "atoms"
    idx = _match_by_position(p, q)
    if idx is None:
        return "positions"
    keep = [c for c in range(p.x.shape[1]) if c != _ANCHOR_COL and c not in _RING_COLS]
    if not torch.allclose(p.x[:, keep], q.x[idx][:, keep], atol=1e-5):
        return "features"
    if not torch.allclose(p.x[:, _RING_COLS], q.x[idx][:, _RING_COLS], atol=1e-5):
        notes.append("ring perception order")
    if not torch.equal(p.mask_bound_atoms, q.mask_bound_atoms[idx]):
        return "mask_bound_atoms"
    anchor = _anchor_problem(p, q, idx)
    if anchor == "tie":
        notes.append("anchor tie")
    elif anchor is not None:
        return anchor
    if bool(p.is_first_lig) != bool(q.is_first_lig):
        return "first ligand"
    inverse = {int(j): i for i, j in enumerate(idx.tolist())}
    ep = {tuple(e) for e in p[key, "bond", key].edge_index.T.tolist()}
    eq = {(inverse[s], inverse[t]) for s, t in q[key, "bond", key].edge_index.T.tolist()}
    if ep != eq:
        return "bonds"
    if key != "ligand_1":
        tq = {
            (inverse[s], inverse[t], frozenset(inverse[m] for m in moved))
            for s, t, moved in _torsions(q, key)
        }
        if _torsions(p, key) != tq:
            notes.append("torsion mask order")
    return None


def same_graph(a, b) -> str | None:
    """None if two graphs agree on everything the model and sampler read.

    Atoms are matched by position within each ligand, because their pipeline
    orders a ligand's atoms by Python set iteration over the original .gml node
    ids, which a rebuild cannot reproduce. Three other outcomes follow from that
    order and are reported separately rather than as failures: which of two
    equidistant donors becomes the anchor, which smallest rings RDKit picks
    through the metal (ring-size and ring-count features), and which rotatable
    bonds their torsion mask covers (it only fills the first n_atoms edges).
    """
    if list(a.agent_keys) != list(b.agent_keys):
        return "agent keys"
    notes: list[str] = []
    for key in a.agent_keys:
        problem = _agent_problem(a[key], b[key], key, notes)
        if problem is not None:
            return f"{key} {problem}"
    return ", ".join(sorted(set(notes))) or None


def one(task: tuple[str, str | None, bool]) -> tuple[str, str]:
    src, dst, check = task
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # their code prints a lot
            data = torch.load(src, map_location="cpu", weights_only=False)
            G = complex_graph(data)
            rebuilt = preprocess(G if check else strip_hydrogens(G))
        if check:
            diff = same_graph(data, rebuilt) if rebuilt is not None else "dropped"
            return Path(src).stem, diff or "ok"
        if rebuilt is None:
            return Path(src).stem, "no ligands left"
        torch.save(rebuilt, dst)
        return Path(src).stem, "ok"
    except Exception as exc:  # report and carry on, as their preprocessing does
        return Path(src).stem, f"failed: {type(exc).__name__}: {exc}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst")
    parser.add_argument("--check", action="store_true", help="Rebuild with H and compare")
    parser.add_argument("--ids", help="Only these complex ids (one per line)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve() if args.dst else None
    ids = Path(args.ids).resolve() if args.ids else None
    # featurize_mol reads ./data/atomic_features_standard.csv relative to the cwd.
    os.chdir(TMCGEN)
    files = sorted(src.glob("*.pt"))
    if ids:
        wanted = {line.strip() for line in open(ids) if line.strip()}
        files = [f for f in files if f.stem in wanted]
    files = files[: args.limit] if args.limit else files
    if not args.check:
        dst.mkdir(parents=True, exist_ok=True)
        files = [f for f in files if not (dst / f.name).exists()]
    tasks = [(str(f), None if args.check else str(dst / f.name), args.check) for f in files]

    counts: dict[str, int] = {}
    examples: dict[str, list[str]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for cid, status in pool.map(one, tasks, chunksize=16):
            kind = status.split(":")[0] if status.startswith("failed") else status
            counts[kind] = counts.get(kind, 0) + 1
            if status != "ok":
                examples.setdefault(kind, []).append(f"{cid} ({status})")
    print(f"{len(tasks)} graphs from {src}")
    for kind, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {kind}: {n}  {examples.get(kind, [])[:3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
