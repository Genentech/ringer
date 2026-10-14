#!/usr/bin/env python
"""Reject reconstructed conformers whose ring torsions drifted during ring closure.

This is the rejection step described in the RINGER paper: "Additionally, we reject a sample from
RINGER if the ring torsion fingerprint deviation before versus after optimization with Equation (3)
is larger than 0.01, which further improves the quality of generated ensembles." The metrics
reported in the paper (Figure 3, Table S.7) were computed on the conformers kept by this step.

For each generated conformer, the ring dihedrals are re-measured from the reconstructed Cartesian
geometry and compared against the dihedrals the diffusion model actually sampled, using the same
ring TFD as in evaluation. Conformers at or above the threshold are dropped.

Run it on the output of `scripts/reconstruct_single.py` and pass the filtered mols to
`scripts/compute_metrics_single.py`; see the README for an example.
"""

import logging
import pickle
from pathlib import Path
from typing import Any, Iterable, List, Optional, Union

import numpy as np
import pandas as pd
import typer
from rdkit import Chem

from ringer.utils import internal_coords


def load_pickle(path: Union[str, Path]) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(path: Union[str, Path], data: Any) -> None:
    with open(path, "wb") as f:
        pickle.dump(data, f)


def compute_reconstruction_tfd(
    mol_path: Union[str, Path], dihedrals_sampled: pd.DataFrame
) -> np.ndarray:
    """rTFD between the sampled ring dihedrals and those realized in the reconstructed mol."""
    ics = internal_coords.get_macrocycle_distances_and_angles_from_file(mol_path, mol_key=None)
    dihedrals_reconstructed = ics["dihedral"]

    if not dihedrals_sampled.columns.equals(dihedrals_reconstructed.columns):
        raise ValueError(f"Ring atom indices don't match for '{mol_path}'")
    if len(dihedrals_sampled) != len(dihedrals_reconstructed):
        raise ValueError(
            f"'{mol_path}' has {len(dihedrals_reconstructed)} conformers but "
            f"{len(dihedrals_sampled)} were sampled; the filter must be applied to the "
            "unfiltered reconstruction output"
        )

    dev = dihedrals_reconstructed.to_numpy() - dihedrals_sampled.to_numpy()
    dev = (dev + np.pi) % (2 * np.pi) - np.pi
    return np.abs(dev).sum(axis=1) / (np.pi * dev.shape[1])


def extract_conformers(mol: Chem.Mol, conf_idxs: Iterable[int]) -> Chem.Mol:
    new_mol = Chem.Mol(mol, quickCopy=True)
    for conf_idx in conf_idxs:
        new_mol.AddConformer(Chem.Conformer(mol.GetConformer(int(conf_idx))), assignId=True)
    return new_mol


def reject(
    structures_path: str = typer.Argument(..., help="Path to samples.pickle"),
    mol_dir: str = typer.Argument(..., help="Directory of reconstructed mols"),
    out_dir: str = typer.Argument(..., help="Directory to write filtered mols to"),
    idx: Optional[int] = typer.Option(
        None, help="Only process the molecule at this index (as in reconstruct_single.py)"
    ),
    tfd_threshold: float = typer.Option(0.01, help="Reject conformers with rTFD drift >= this"),
) -> None:
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    structures_dict = load_pickle(structures_path)
    fnames: List[str] = list(structures_dict.keys())
    selected = fnames if idx is None else [fnames[idx]]

    n_total = n_kept = 0
    for fname in selected:
        mol_name = Path(fname).name
        mol_path = Path(mol_dir) / mol_name
        if not mol_path.exists():
            logging.warning(f"Skipping '{mol_name}', no reconstructed mol found")
            continue

        tfd = compute_reconstruction_tfd(mol_path, structures_dict[fname]["dihedral"])
        conf_idxs_to_keep = np.flatnonzero(tfd < tfd_threshold)

        n_total += len(tfd)
        n_kept += len(conf_idxs_to_keep)
        logging.info(
            f"{mol_name}: keeping {len(conf_idxs_to_keep)}/{len(tfd)} conformers "
            f"({100 * (1 - len(conf_idxs_to_keep) / len(tfd)):.1f}% rejected)"
        )

        if len(conf_idxs_to_keep) == 0:
            logging.warning(f"'{mol_name}' has no conformers left, not writing it")
            continue

        mol = load_pickle(mol_path)
        if isinstance(mol, dict):
            mol = mol["rd_mol"]
        save_pickle(output_dir / mol_name, extract_conformers(mol, conf_idxs_to_keep))

    if n_total:
        logging.info(
            f"Total: kept {n_kept}/{n_total} conformers "
            f"({100 * (1 - n_kept / n_total):.1f}% rejected)"
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    typer.run(reject)


if __name__ == "__main__":
    main()
