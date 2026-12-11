
"""Molecular visualization and conformer generation."""

import logging
from dataclasses import dataclass
from typing import Optional

from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
MAX_ATOMS = 300
EMBEDDING_TIMEOUT = 10

BACKGROUND_COLOR = "#FFFFFF"

REPRESENTATIONS = (
    "Ball and stick",
    "Stick",
    "Space filling",
)


@dataclass(frozen=True)
class ConformerResult:
    mol_block: str
    method: str
    optimization_status: str


def parse_molecule(smiles: str) -> Chem.Mol:
    """Parse and validate a SMILES representation."""

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Enter a molecular SMILES representation.")

    mol = Chem.MolFromSmiles(smiles.strip())

    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid molecular structure.")

    return mol


def generate_2d_image(
    smiles: str,
    size: tuple[int, int] = (600, 400),
):
    """Generate a raster depiction of a molecule."""

    mol = parse_molecule(smiles)
    rdDepictor.Compute2DCoords(mol)

    return Draw.MolToImage(mol, size=size)


def generate_2d_svg(
    smiles: str,
    width: int = 600,
    height: int = 400,
) -> str:
    """Generate a scalable molecular structure diagram."""

    mol = parse_molecule(smiles)

    rdDepictor.Compute2DCoords(mol)

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()

    options.padding = 0.12
    options.bondLineWidth = 1.8
    options.addStereoAnnotation = True
    options.setBackgroundColour((1.0, 1.0, 1.0))

    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()

    return drawer.GetDrawingText()


def generate_3d_conformer(
    smiles: str,
) -> Optional[ConformerResult]:
    """Generate a reproducible, computed molecular conformer."""

    mol = parse_molecule(smiles)

    if len(Chem.GetMolFrags(mol)) != 1:
        return None

    if mol.GetNumAtoms() > MAX_ATOMS:
        return None

    try:
        mol = Chem.AddHs(mol)

        if mol.GetNumAtoms() > MAX_ATOMS:
            return None

        params = AllChem.ETKDGv3()
        params.randomSeed = RANDOM_SEED
        params.numThreads = 1
        params.maxIterations = 100
        params.enforceChirality = True

        if hasattr(params, "timeout"):
            params.timeout = EMBEDDING_TIMEOUT

        conformer_id = AllChem.EmbedMolecule(mol, params)

        if conformer_id < 0:
            params.useRandomCoords = True
            conformer_id = AllChem.EmbedMolecule(
                mol,
                params,
            )

        if conformer_id < 0:
            return None

        method = "ETKDGv3"
        status = "Not optimized"

        try:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                method = "ETKDGv3 / MMFF94"

                result = AllChem.MMFFOptimizeMolecule(
                    mol,
                    mmffVariant="MMFF94",
                    maxIters=500,
                    confId=conformer_id,
                )

            elif AllChem.UFFHasAllMoleculeParams(mol):
                method = "ETKDGv3 / UFF"

                result = AllChem.UFFOptimizeMolecule(
                    mol,
                    maxIters=500,
                    confId=conformer_id,
                )

            else:
                result = None

            if result == 0:
                status = "Converged"

            elif result == 1:
                status = "Iteration limit reached"

            elif result == -1:
                status = "Optimization unavailable"

            elif result is None:
                status = "Force-field parameters unavailable"

        except Exception:
            logger.exception(
                "Molecular geometry optimization failed."
            )
            status = "Optimization unsuccessful"

        return ConformerResult(
            mol_block=Chem.MolToMolBlock(
                mol,
                confId=conformer_id,
            ),
            method=method,
            optimization_status=status,
        )

    except Exception:
        logger.exception(
            "Molecular conformer generation failed."
        )
        return None


def create_3d_viewer(
    mol_block: str,
    representation: str = "Ball and stick",
    show_hydrogens: bool = False,
    height: int = 380,
):
    """Create an interactive molecular viewer."""

    import py3Dmol

    styles = {
        "Ball and stick": {
            "stick": {
                "radius": 0.13,
            },
            "sphere": {
                "scale": 0.25,
            },
        },
        "Stick": {
            "stick": {
                "radius": 0.16,
            },
        },
        "Space filling": {
            "sphere": {
                "scale": 1.0,
            },
        },
    }

    if representation not in styles:
        raise ValueError(
            "Unsupported molecular representation."
        )

    mol = Chem.MolFromMolBlock(
        mol_block,
        removeHs=False,
    )

    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError("Invalid molecular coordinates.")

    if not show_hydrogens:
        mol = Chem.RemoveHs(mol)

    display_block = Chem.MolToMolBlock(mol)

    view = py3Dmol.view(
        width="100%",
        height=height,
    )

    view.addModel(display_block, "mol")
    view.setBackgroundColor(BACKGROUND_COLOR)
    view.setStyle({}, styles[representation])

    view.zoomTo()
    view.render()

    return view


def generate_viewer_html(
    conformer: ConformerResult,
    representation: str = "Ball and stick",
    show_hydrogens: bool = False,
    height: int = 380,
) -> str:
    """Generate embeddable HTML for the molecular viewer."""

    view = create_3d_viewer(
        mol_block=conformer.mol_block,
        representation=representation,
        show_hydrogens=show_hydrogens,
        height=height,
    )

    return view.write_html(fullpage=False)


def conformer_to_sdf(
    conformer: ConformerResult,
) -> bytes:
    """Export molecular coordinates and conformer metadata."""

    fields = (
        "\n>  <Conformer_Method>\n"
        f"{conformer.method}\n\n"
        ">  <Optimization_Status>\n"
        f"{conformer.optimization_status}\n\n"
        ">  <Random_Seed>\n"
        f"{RANDOM_SEED}\n\n"
        ">  <Structure_Type>\n"
        "Computed molecular conformer\n\n"
    )

    sdf = (
        conformer.mol_block.rstrip()
        + "\n"
        + fields
        + "$$$$\n"
    )

    return sdf.encode("utf-8")
