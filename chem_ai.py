import requests
from chem_describer import describe_molecule

def name_to_smiles(name: str):
    """Convert a compound name into a SMILES string using PubChem."""
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{name}/property/CanonicalSMILES/JSON"
    )

    try:
        resp = requests.get(url, timeout=5)
        data = resp.json()

        smiles = data["PropertyTable"]["Properties"][0]["CanonicalSMILES"]
        return smiles

    except Exception as e:
        return None


def describe_name(name: str) -> str:
    """Describe a molecule by its common name."""
    smiles = name_to_smiles(name)

    if smiles is None:
        return f"Could not find a molecule named '{name}'."

    explanation = describe_molecule(smiles)
    return f"(Name: {name}, SMILES: {smiles})\n\n" + explanation


if __name__ == "__main__":
    print("Enter a molecule name (e.g. ethanol, acetone, caffeine):")
    name = input("> ").strip()
    print("\n=== AI-generated description ===\n")
    print(describe_name(name))
