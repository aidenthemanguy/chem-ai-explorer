import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

df = pd.read_csv("esol.csv")

def compute_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {
        "MolWt": Descriptors.MolWt(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "TPSA": Descriptors.TPSA(mol),
        "LogP": Descriptors.MolLogP(mol),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(mol)
    }

rows = []
for i, row in df.iterrows():
    smi = row["smiles"]
    desc = compute_descriptors(smi)
    if desc is None:
        continue
    desc["logS"] = row["measured log solubility in mols per litre"]
    rows.append(desc)

desc_df = pd.DataFrame(rows)
desc_df.to_csv("esol_descriptors.csv", index=False)

print("Saved esol_descriptors.csv with shape:", desc_df.shape)
