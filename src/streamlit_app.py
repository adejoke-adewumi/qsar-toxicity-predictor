
import logging
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import smiles_to_descriptors, smiles_to_fingerprint

st.set_page_config(
    page_title="QSAR Toxicity Predictor",
    page_icon="🧬",
    layout="wide",
)

MODEL_PATH = PROJECT_ROOT / "models" / "rf_model.pkl"
logger = logging.getLogger(__name__)

st.title("🧬 QSAR Toxicity Predictor")

st.markdown("""
A molecular bioactivity screening tool based on the NIH Tox21 dataset,
RDKit molecular fingerprints, and Random Forest classifiers.

Enter a SMILES representation to explore predicted assay activity
across available Tox21 endpoints.

**Developed by Agbailu Adejoke Adewumi**  
Environmental Science and Engineering · Computational Toxicology ·
Molecular Dynamics · AI for Science
""")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None

    data = joblib.load(MODEL_PATH)

    models = data["models"]
    target_names = data["target_names"]

    if len(models) != len(target_names):
        raise ValueError("Model and endpoint counts do not match.")

    return models, target_names


try:
    models, target_names = load_model()

except Exception:
    logger.exception("Failed to load the saved Random Forest models.")

    models, target_names = None, None

    st.error(
        "The saved model could not be loaded. "
        "Please check the model artifact and application logs."
    )


st.sidebar.header("Example Molecules")

examples = {
    "PFOA (Environmental Contaminant)": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine": "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
    "Benzene": "c1ccccc1",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "3-BHA": "COc1ccc(O)cc1C(C)(C)C",
}

selected = st.sidebar.selectbox(
    "Load an example:",
    ["-- Choose --"] + list(examples.keys()),
)

default_smiles = examples.get(selected, "")

smiles_input = st.text_input(
    "Enter SMILES string:",
    value=default_smiles,
    placeholder="e.g. CCO for ethanol",
).strip()

if smiles_input:
    mol = Chem.MolFromSmiles(smiles_input)

    if mol is None or mol.GetNumAtoms() == 0:
        st.error("Invalid SMILES. Please check the molecular representation.")

    else:
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("Molecular Structure")
            st.image(Draw.MolToImage(mol, size=(300, 300)))

            st.subheader("Molecular Descriptors")
            descriptors = smiles_to_descriptors(smiles_input)

            if descriptors:
                for name, value in descriptors.items():
                    st.metric(name, f"{value:.2f}")

        with col2:
            st.subheader("Predicted Tox21 Assay Activity")

            if models is None:
                st.warning(
                    "The trained model artifact is unavailable. "
                    "Generate it by running:"
                )
                st.code("python src/model_rf.py", language="bash")

            else:
                fp = smiles_to_fingerprint(smiles_input)
                predictions = {}

                if fp is not None:
                    for model, target in zip(models, target_names):
                        if (
                            model is None
                            or not hasattr(model, "classes_")
                            or 1 not in model.classes_
                        ):
                            continue

                        class_index = list(model.classes_).index(1)

                        score = model.predict_proba(
                            fp.reshape(1, -1)
                        )[0, class_index]

                        predictions[target] = float(score)

                if not predictions:
                    st.warning("No valid endpoint predictions are available.")

                else:
                    pred_df = pd.DataFrame({
                        "Endpoint": list(predictions.keys()),
                        "Activity Score": list(predictions.values()),
                    }).sort_values("Activity Score")

                    fig, ax = plt.subplots(figsize=(8, 5))

                    ax.barh(
                        pred_df["Endpoint"],
                        pred_df["Activity Score"],
                        color="#3979A8",
                    )

                    ax.set_xlabel("Predicted assay activity score")
                    ax.set_xlim(0, 1)
                    ax.set_title("Tox21 Endpoint Predictions")

                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    st.dataframe(
                        pred_df.sort_values(
                            "Activity Score",
                            ascending=False,
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )

                    st.caption(
                        "Scores are uncalibrated Random Forest probability "
                        "estimates, not validated measures of overall "
                        "chemical toxicity."
                    )

st.divider()

st.subheader("Scientific Limitations")

st.markdown("""
- Predictions are based on 2D molecular structure alone.
- Tox21 assay activity does not establish organism-level toxicity.
- Predictions for structurally unfamiliar compounds may be unreliable;
  a formal applicability-domain assessment has not yet been implemented.
- Predicted scores have not undergone probability calibration.
- Intended for research and educational exploration,
  not regulatory or clinical decision-making.
""")

st.caption(
    "Data: NIH Tox21 | Model: Random Forest | "
    "RDKit · scikit-learn · Streamlit"
)
