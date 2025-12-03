from flask import Flask, render_template, request, jsonify
import requests
from urllib.parse import quote_plus
import base64
from io import BytesIO

from chem_describer import describe_molecule

from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D


app = Flask(__name__)

# ---------------------------------------------------------
# LOCAL BACKUP DICTIONARY
# ---------------------------------------------------------
LOCAL_MOLECULES = {
    # Very simple basics
    "water": "O",
    "h2o": "O",
    "methane": "CH4",
    "ch4": "CH4",
    "ethane": "CC",
    "propane": "CCC",
    "butane": "CCCC",

    # Common alcohols
    "methanol": "CO",
    "ethanol": "CCO",
    "propanol": "CCCO",
    "isopropanol": "CC(O)C",
    "isopropyl alcohol": "CC(O)C",

    # Simple carbonyls, acids, esters, amides
    "formaldehyde": "C=O",
    "acetaldehyde": "CC=O",
    "acetone": "CC(=O)C",
    "formic acid": "C(=O)O",
    "acetic acid": "CC(=O)O",
    "lactic acid": "CC(C(=O)O)O",
    "ethyl acetate": "CCOC(=O)C",
    "acetamide": "CC(=O)N",

    # Aromatics & substituted aromatics
    "benzene": "c1ccccc1",
    "toluene": "Cc1ccccc1",
    "phenol": "Oc1ccccc1",
    "aniline": "Nc1ccccc1",
    "nitrobenzene": "O=[N+](=O)c1ccccc1",

    # Simple heterocycles / polar solvents
    "pyridine": "c1ccncc1",
    "acetonitrile": "CC#N",
    "dimethyl sulfoxide": "CS(=O)C",
    "dmso": "CS(=O)C",

    # Biomolecule-like / acids / bases
    "glycine": "NCC(=O)O",
    "alanine": "CC(N)C(=O)O",
    "citric acid": "C(C(=O)O)C(CC(=O)O)(C(=O)O)O",

    # Caffeine & friends
    "caffeine": "Cn1c(=O)c2n(C)c(=O)n(C)c2n1",

    # A few misc
    "chloroform": "ClC(Cl)Cl",
    "hydrochloric acid": "Cl",  # model representation
}

# ---------------------------------------------------------
# NAME ➝ SMILES HELPER
# ---------------------------------------------------------
def name_to_smiles_and_cid(name: str):
    """
    Convert a molecule name into (SMILES, CID).

    Strategy:
      1) Use LOCAL_MOLECULES to get an initial SMILES if possible.
      2) Always TRY PubChem to get a CID (and canonical SMILES).
      3) If PubChem fails, fall back to the local SMILES (if we had one).
    """
    name_lower = name.lower().strip()
    smiles = None
    cid = None

    # 1) Local dictionary SMILES (fallback)
    if name_lower in LOCAL_MOLECULES:
        smiles = LOCAL_MOLECULES[name_lower]
        print(f"[Local DB] Found SMILES for '{name_lower}': {smiles}")

    # 2) Try PubChem for canonical SMILES (CID is included automatically)
    from urllib.parse import quote_plus
    encoded = quote_plus(name)
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{encoded}/property/CanonicalSMILES/JSON"
    )
    print(f"\n[PubChem] Request URL: {url}")

    try:
        resp = requests.get(url, timeout=10)
        print("[PubChem] Status:", resp.status_code)

        if resp.status_code == 200:
            data = resp.json()
            props = data["PropertyTable"]["Properties"][0]

            pubchem_smiles = props.get("CanonicalSMILES")
            cid = props.get("CID")  # CID is included in this response

            print(f"[PubChem] Found SMILES: {pubchem_smiles}, CID: {cid}")

            # If we didn't have a local SMILES, use PubChem's
            if smiles is None and pubchem_smiles:
                smiles = pubchem_smiles
        else:
            # Log part of any error for debugging
            print("[PubChem] Response snippet:", resp.text[:300])
    except Exception as e:
        print("[PubChem] ERROR:", repr(e))

    # At this point:
    #  - smiles may come from local dict, PubChem, or be None
    #  - cid is either an integer or None
    return smiles, cid




def smiles_to_png_data_url(smiles, size=(300, 300)):
    """
    Generate a nicer 2D PNG depiction from SMILES and return a data URL string.

    - Uses RDKit's 2D drawer (rdMolDraw2D) for cleaner depictions.
    - For very small molecules (like water), explicitly adds hydrogens so
      the structure looks like O–H–H instead of just a lonely "O".
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print("[2D IMAGE] MolFromSmiles returned None")
            return None

        # For tiny molecules, add explicit hydrogens so they don't look empty
        if mol.GetNumAtoms() <= 3:
            mol = Chem.AddHs(mol)

        # Generate 2D coordinates
        try:
            AllChem.Compute2DCoords(mol)
        except Exception as e:
            print("[2D IMAGE] Compute2DCoords warning:", repr(e))

        # Use RDKit's 2D drawer (Cairo backend)
        w, h = size
        drawer = rdMolDraw2D.MolDraw2DCairo(w, h)

        try:
            rdMolDraw2D.PrepareMolForDrawing(mol)
        except Exception as e:
            # If preparation fails (e.g. kekulization), just draw as-is
            print("[2D IMAGE] PrepareMolForDrawing warning:", repr(e))

        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        png_bytes = drawer.GetDrawingText()

        # Encode as base64
        b64 = base64.b64encode(png_bytes).decode("utf-8")
        return "data:image/png;base64," + b64

    except Exception as e:
        print("[2D IMAGE] Error generating PNG:", repr(e))
        # As a last resort, try the simpler MolToImage path
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            img = Draw.MolToImage(mol, size=size)
            buf = BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return "data:image/png;base64," + b64
        except Exception as e2:
            print("[2D IMAGE] Fallback MolToImage also failed:", repr(e2))
            return None



# ---------------------------------------------------------
# ROUTES
# ---------------------------------------------------------

@app.route("/")
def index():
    print("[Flask] Serving index.html")
    return render_template("index.html")


@app.route("/api/describe", methods=["POST"])
def api_describe():
    data = request.get_json() or {}
    name = (data.get("name") or "").strip()
    mode = (data.get("mode") or "both").lower()

    if not name:
        return jsonify({"error": "No molecule name provided."}), 400

    smiles, cid = name_to_smiles_and_cid(name)
    if smiles is None:
        return jsonify({"error": f"No molecule found matching '{name}'."}), 404

    description = describe_molecule(smiles, mode=mode)
    image_data_url = smiles_to_png_data_url(smiles)

    return jsonify({
        "name": name,
        "smiles": smiles,
        "cid": cid,
        "description": description,
        "image": image_data_url,
    })

    return jsonify({
        "name": name,
        "smiles": smiles,
        "cid": cid,
        "description": description,
        "image": image_data_url,
    })


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Starting Chem AI Flask server...")
    app.run(debug=True)

