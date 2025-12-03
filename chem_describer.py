import numpy as np
from collections import Counter
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from tensorflow import keras

# Paths to models
REG_MODEL_PATH = "chem_model.keras"
SOL_MODEL_PATH = "solubility_class_model.keras"
POL_MODEL_PATH = "polarity_class_model.keras"

# Load models once
reg_model = keras.models.load_model(REG_MODEL_PATH)
sol_model = keras.models.load_model(SOL_MODEL_PATH)
pol_model = keras.models.load_model(POL_MODEL_PATH)

# Must match training
FEATURE_COLS = [
    "MolWt",
    "NumHDonors",
    "NumHAcceptors",
    "TPSA",
    "LogP",
    "NumRotatableBonds",
]

# ---------------------------------------------------------
# Functional group detection via SMARTS
# ---------------------------------------------------------

FG_SMARTS = [
    ("carboxylic acid", "C(=O)[OX2H1]"),
    ("ester", "C(=O)O[C]"),
    ("amide", "C(=O)N"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("ketone", "[CX3](=O)[#6]"),
    ("alcohol", "[OX2H][CX4]"),
    ("amine", "[NX3;H2,H1,H0;!$(NC=O)]"),
    ("ether", "[OD2]([#6])[#6]"),
    ("halogen (F/Cl/Br/I)", "[F,Cl,Br,I]"),
]


def detect_functional_groups(mol):
    """Very simple substructure-based functional group detection."""
    results = {}
    for name, smarts in FG_SMARTS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            continue
        matches = mol.GetSubstructMatches(patt)
        count = len(matches)
        if count > 0:
            results[name] = count
    return results


# ---------------------------------------------------------
# Descriptor computation
# ---------------------------------------------------------

def compute_descriptors(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "Could not parse SMILES. Check that it's a valid structure.", None

    MolWt = Descriptors.MolWt(mol)
    NumHDonors = Descriptors.NumHDonors(mol)
    NumHAcceptors = Descriptors.NumHAcceptors(mol)
    TPSA = Descriptors.TPSA(mol)
    LogP = Descriptors.MolLogP(mol)
    NumRotatableBonds = Descriptors.NumRotatableBonds(mol)
    NumRings = rdMolDescriptors.CalcNumRings(mol)
    NumAromaticRings = rdMolDescriptors.CalcNumAromaticRings(mol)
    HeavyAtomCount = Descriptors.HeavyAtomCount(mol)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    frac_csp3 = rdMolDescriptors.CalcFractionCSP3(mol)

    fg_counts = detect_functional_groups(mol)

    desc_dict = {
        "MolWt": MolWt,
        "NumHDonors": NumHDonors,
        "NumHAcceptors": NumHAcceptors,
        "TPSA": TPSA,
        "LogP": LogP,
        "NumRotatableBonds": NumRotatableBonds,
        "NumRings": NumRings,
        "NumAromaticRings": NumAromaticRings,
        "HeavyAtomCount": HeavyAtomCount,
        "Formula": formula,
        "FractionCSP3": frac_csp3,
        "FunctionalGroups": fg_counts,
    }

    x = np.array([[desc_dict[col] for col in FEATURE_COLS]], dtype="float32")
    return x, desc_dict, mol


# ---------------------------------------------------------
# Extra chemistry helpers
# ---------------------------------------------------------

def elemental_composition_text(mol, desc):
    counts = Counter(atom.GetSymbol() for atom in mol.GetAtoms())
    # Sort main elements nicely
    order = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Others"]
    parts = []
    total_heavy = desc["HeavyAtomCount"]

    hetero = 0
    for sym, cnt in counts.items():
        if sym not in ["C", "H"]:
            hetero += cnt

    hetero_fraction = hetero / max(total_heavy, 1)

    for sym in order:
        if sym == "Others":
            # anything left
            leftovers = [k for k in counts.keys() if k not in order]
            if leftovers:
                pieces = ", ".join(f"{k}{counts[k]}" for k in leftovers)
                parts.append(f"other elements: {pieces}")
        elif sym in counts:
            parts.append(f"{sym}{counts[sym]}")

    base = "Elemental composition (counting atoms in the RDKit model): " + ", ".join(parts) + "."

    if hetero_fraction < 0.15:
        extra = " Overall, it is dominated by carbon and hydrogen, with relatively few heteroatoms."
    elif hetero_fraction < 0.4:
        extra = " It has a moderate amount of heteroatoms (like N, O, or halogens), giving it some polarity and reactivity."
    else:
        extra = " It is quite heteroatom-rich, which usually correlates with significant polarity and the ability to engage in diverse interactions."

    return base + extra


def aromatic_vs_aliphatic_text(desc):
    arom = desc["NumAromaticRings"]
    rings = desc["NumRings"]
    frac_csp3 = desc["FractionCSP3"]
    formula = desc.get("Formula", "")
    has_carbon = "C" in formula

    # 👉 If there is no carbon, the usual aromatic/aliphatic language doesn't really apply
    if not has_carbon:
        return (
            "It does not contain any carbon atoms, so the usual 'aromatic vs aliphatic' "
            "distinction for organic molecules does not really apply here."
        )

    if arom > 0 and frac_csp3 < 0.3:
        return (
            "Structurally it is strongly aromatic and relatively unsaturated, with a lot of π-character "
            "and not much saturated (sp³) carbon."
        )
    if arom > 0 and frac_csp3 >= 0.3:
        return (
            "It combines aromatic rings with a noticeable amount of saturated (sp³) carbon, "
            "so it has both rigid aromatic regions and more flexible aliphatic parts."
        )
    if rings == 0 and frac_csp3 > 0.4:
        return (
            "It is mostly aliphatic and fairly saturated, dominated by sp³ carbon centers without aromatic rings."
        )
    if rings > 0 and arom == 0:
        return (
            "It contains non-aromatic ring systems, which can still add rigidity and shape without full aromatic character."
        )
    # fallback
    return (
        "Its mix of aromatic and aliphatic character is moderate, without an extreme bias toward either fully aromatic or fully saturated."
    )

def rough_role_description(desc):
    """Very rough 'personality' guess: solvent-like, small organic acid, etc."""
    fg = desc.get("FunctionalGroups", {}) or {}
    mw = desc["MolWt"]
    logp = desc["LogP"]
    tpsa = desc["TPSA"]
    # We'll ignore desc["NumHDonors"] / ["NumHAcceptors"] here to keep ML descriptors unchanged
    formula = desc.get("Formula", "")
    has_carbon = "C" in formula

    has_acid = "carboxylic acid" in fg
    has_amine = "amine" in fg
    has_alcohol = "alcohol" in fg
    arom = desc["NumAromaticRings"]

    # 👉 Special case: no carbon at all → simple inorganic (like water, ammonia, etc.)
    if not has_carbon:
        if mw < 60 and tpsa > 10:
            return (
                "It behaves like a very small, highly polar inorganic molecule "
                "(think of classic examples like water or ammonia), "
                "dominated by strong interactions with water and other polar media."
            )
        else:
            return (
                "It is best thought of as an inorganic species rather than an organic molecule, "
                "so its 'role' is more like a small ionic or polar inorganic component."
            )

    # Some very rough archetypes for carbon-containing (organic) molecules
    if has_acid and mw < 200:
        return "Overall, it looks like a small organic acid, the kind of molecule you might see as a simple reagent or metabolite."
    if has_amine and mw < 250:
        return "Overall, it resembles a small organic amine, potentially behaving like a weak base or intermediate in synthesis."
    if has_alcohol and mw < 100 and logp < 1:
        return "It behaves much like a small polar protic solvent (similar in spirit to common alcohols like methanol or ethanol)."
    if arom > 0 and logp > 1.5 and mw < 200:
        return "Its aromatic, moderately lipophilic character makes it reminiscent of simple aromatic solvents or building-block aromatics."
    if mw > 300 and tpsa > 75 and (has_acid or has_amine or "amide" in fg):
        return "Its size and functionality give it a 'biomolecule-like' feel—something you might encounter in metabolites, pharmaceuticals, or biochemical pathways."

    return (
        "Its combination of size, polarity, and functional groups makes it a fairly typical organic molecule, "
        "not obviously extreme in any single property."
    )

def functional_group_text(desc):
    fg = desc.get("FunctionalGroups", {}) or {}
    names = list(fg.keys())

    arom_rings = desc["NumAromaticRings"]
    if arom_rings > 0 and "aromatic ring system" not in names:
        names.append("aromatic ring system")

    if not names:
        return (
            "No common functional groups were picked up by this simple pattern set. "
            "That doesn’t mean they’re absent—just that they don’t match the basic SMARTS "
            "rules I’m using here."
        )

    parts = []
    for name in names:
        count = fg.get(name, 1)
        if count == 1:
            parts.append(name)
        else:
            parts.append(f"{count} {name} groups")

    if len(parts) == 1:
        return f"Detected functional group(s): {parts[0]}."
    else:
        nice_list = ", ".join(parts[:-1]) + f", and {parts[-1]}"
        return f"Detected functional group(s): {nice_list}."


def classify_state_room_temp(mw, logS_pred, logp):
    """
    Very rough heuristic guess of physical state at room temperature.

    Uses:
      - molecular weight (mw)
      - predicted logS (log10 solubility in water, mol/L)
      - logP (octanol/water partition from RDKit)

    This is intentionally simple and only meant for intuition.
    """

    # Very small, nonpolar, and poorly water-soluble → likely gas / very volatile
    # Examples this is aiming for: things like small hydrocarbons.
    if mw < 45 and logp > 0.5 and logS_pred < -1.0:
        return "likely a gas or very volatile substance at room temperature (very rough guess)."

    # Most small–medium organic molecules end up here
    if mw < 200:
        return "likely a liquid at room temperature, especially in pure form."

    # Larger stuff → usually solid
    return "likely a solid at room temperature."


def classify_acid_base(desc):
    fg = desc.get("FunctionalGroups", {}) or {}
    has_acid = "carboxylic acid" in fg
    has_amine = "amine" in fg
    # Super rough logic
    if has_acid and has_amine:
        return (
            "From the functional groups, it looks like it could behave as both an acid "
            "and a base (amphoteric or even zwitterionic in some conditions)."
        )
    if has_acid:
        return (
            "Because it contains at least one carboxylic acid group, it will typically "
            "behave as a weak Brønsted acid in water."
        )
    if has_amine:
        return (
            "The presence of amine functionality suggests weakly basic behavior in water, "
            "able to accept protons and form ammonium-like species."
        )
    return (
        "No obvious strongly acidic or basic functional groups were detected, so it is "
        "likely to be overall neutral under typical conditions."
    )


def classify_miscibility(sol_label, pol_label):
    # Water miscibility
    if sol_label == 2:
        water_text = "It should mix very well with water (high aqueous solubility)."
    elif sol_label == 1:
        water_text = (
            "It is expected to have moderate water solubility—partly miscible but not perfectly."
        )
    else:
        water_text = (
            "It is predicted to have poor water solubility, so it likely separates from water."
        )

    # Organic solvents
    if pol_label in (2, 3):
        organic_text = (
            "Its lipophilic character suggests good solubility in organic solvents like hexane, "
            "chloroform, or other nonpolar/aprotic media."
        )
    elif pol_label == 1:
        organic_text = (
            "With moderate polarity, it may dissolve in both polar organic solvents (like ethanol) "
            "and to some extent in water."
        )
    else:
        organic_text = (
            "Being very polar, it will prefer polar solvents such as water, methanol, or other "
            "highly polar media."
        )

    return water_text, organic_text


def generic_hazard_text(desc, logp):
    fg = desc.get("FunctionalGroups", {}) or {}
    hints = []

    if "carboxylic acid" in fg:
        hints.append(
            "Carboxylic acids are often corrosive or irritating, especially in concentrated form."
        )
    if "amine" in fg:
        hints.append(
            "Amines commonly have strong odors and can be irritating to skin, eyes, and mucous membranes."
        )
    if any("halogen" in k for k in fg.keys()):
        hints.append(
            "Halogenated organic compounds can sometimes be more persistent and potentially more toxic; "
            "they should be handled cautiously."
        )

    if logp > 3:
        hints.append(
            "High lipophilicity (large logP) can correlate with bioaccumulation potential, "
            "so environmental and biological persistence may be a concern."
        )

    if not hints:
        hints.append(
            "Nothing in this simple analysis screams 'unusually hazardous', but any lab chemical "
            "should still be handled with basic PPE (gloves, goggles) and common sense."
        )

    hints.append(
        "This is only a qualitative, model-based guess. For real safety decisions, always consult "
        "official safety data (SDS), regulatory documents, and a qualified instructor or chemist."
    )

    return "• " + "\n• ".join(hints)

from rdkit.Chem import Descriptors  # already imported at top, so don't duplicate if it's there

def hydrogen_bond_counts(mol):
    """Estimate H-bond donors/acceptors using a hydrogen-added copy."""
    from rdkit import Chem
    molH = Chem.AddHs(mol)
    donors = Descriptors.NumHDonors(molH)
    acceptors = Descriptors.NumHAcceptors(molH)
    return donors, acceptors



def interpret_properties(desc, logS_pred, sol_label, pol_label, mol):
    mw = desc["MolWt"]
    donors = desc["NumHDonors"]
    acceptors = desc["NumHAcceptors"]
    tpsa = desc["TPSA"]
    logp = desc["LogP"]
    rot_bonds = desc["NumRotatableBonds"]
    rings = desc["NumRings"]
    arom_rings = desc["NumAromaticRings"]
    formula = desc["Formula"]
    heavy = desc["HeavyAtomCount"]

    # Size category
    if mw < 60:
        size_desc = "very small"
    elif mw < 150:
        size_desc = "small"
    elif mw < 400:
        size_desc = "medium-sized"
    else:
        size_desc = "relatively large"

    # Rings & aromaticity (detailed lines)
    if rings == 0:
        ring_desc = "• It has no ring systems in its structure."
    elif arom_rings == rings and rings > 0:
        ring_desc = f"• It contains {rings} aromatic ring(s), suggesting a conjugated π-system."
    elif arom_rings > 0:
        ring_desc = (
            f"• It contains {rings} ring(s), including {arom_rings} aromatic ring(s), "
            "indicating some degree of conjugation."
        )
    else:
        ring_desc = f"• It contains {rings} non-aromatic ring(s)."

    # H-bonding
    if donors == 0 and acceptors == 0:
        hb_desc = "• It has no obvious hydrogen-bonding groups."
    else:
        parts = []
        if donors > 0:
            parts.append(f"{donors} hydrogen bond donor(s)")
        if acceptors > 0:
            parts.append(f"{acceptors} hydrogen bond acceptor(s)")
        hb_desc = "• It can participate in hydrogen bonding via " + " and ".join(parts) + "."

    # Polarity from classifier
    if pol_label == 0:
        pol_qual = "very polar"
        pol_text = "strongly favoring aqueous (water-like) environments."
    elif pol_label == 1:
        pol_qual = "moderately polar"
        pol_text = "balancing compatibility between water and common organic solvents."
    elif pol_label == 2:
        pol_qual = "lipophilic"
        pol_text = "preferring organic or oily media over water."
    else:
        pol_qual = "strongly lipophilic"
        pol_text = "poorly compatible with water and strongly attracted to nonpolar environments."

    polarity_desc = f"• The polarity classifier sees it as {pol_qual}, {pol_text}"

    # Solubility class
    if sol_label == 2:
        sol_class_text = "highly soluble in water."
    elif sol_label == 1:
        sol_class_text = "moderately soluble in water."
    else:
        sol_class_text = "poorly soluble in water."

    sol_desc = (
        f"• The solubility classifier predicts it to be {sol_class_text} "
        f"(regression model logS ≈ {logS_pred:.2f}, where logS is log10(mol/L))."
    )

    # Flexibility
    if rot_bonds == 0:
        flex_desc = "• Structurally, it appears quite rigid with no rotatable bonds."
    elif rot_bonds <= 3:
        flex_desc = "• It has limited conformational flexibility with a few rotatable bonds."
    else:
        flex_desc = "• It is fairly flexible, with multiple rotatable bonds allowing many conformations."

    size_sentence = (
        f"It is a {size_desc} molecule with empirical formula {formula}, "
        f"approximately {mw:.1f} g/mol in molecular weight, and {heavy} heavy (non-hydrogen) atoms."
    )
    tpsa_sentence = (
        f"Its topological polar surface area (TPSA) is {tpsa:.1f} Å², "
        f"and its logP (octanol/water partition coefficient, from RDKit) is {logp:.2f}."
    )

    state_guess = classify_state_room_temp(mw, logS_pred, logp)
    acid_base_text = classify_acid_base(desc)
    water_misc, organic_misc = classify_miscibility(sol_label, pol_label)
    hazard_text = generic_hazard_text(desc, logp)
    comp_text = elemental_composition_text(mol, desc)
    arom_text = aromatic_vs_aliphatic_text(desc)
    role_text = rough_role_description(desc)

    return (
        size_sentence,
        tpsa_sentence,
        ring_desc,
        hb_desc,
        polarity_desc,
        sol_desc,
        flex_desc,
        state_guess,
        acid_base_text,
        water_misc,
        organic_misc,
        hazard_text,
        comp_text,
        arom_text,
        role_text,
    )




from collections import Counter  # you already have this at the top, so don't duplicate it

def valence_electron_info(mol):
    """
    Estimate the total number of valence electrons in the molecule,
    assuming a neutral molecule and typical main-group valences.

    This is a simple, educational estimate — not a full quantum calculation.
    """
    from rdkit import Chem
    # Typical valence electrons for common elements (neutral atoms)
    valence_map = {
        "H": 1,
        "C": 4,
        "N": 5,
        "O": 6,
        "F": 7,
        "P": 5,
        "S": 6,
        "Cl": 7,
        "Br": 7,
        "I": 7,
        # You can add more if you start using them a lot
        # e.g. "Na": 1, "K": 1, "Mg": 2, etc.
    }

    # Add explicit hydrogens so things like water don't get their H ignored
    molH = Chem.AddHs(mol)

    counts = Counter(atom.GetSymbol() for atom in molH.GetAtoms())
    total_valence = 0
    breakdown_parts = []
    unknown_elements = []

    for sym, count in counts.items():
        ve = valence_map.get(sym)
        if ve is None:
            unknown_elements.append(sym)
            continue
        contrib = ve * count
        total_valence += contrib
        breakdown_parts.append(f"{sym}: {ve} × {count} = {contrib}")

    if breakdown_parts:
        breakdown = "; ".join(breakdown_parts)
        text = (
            f"Estimated total valence electrons (for a neutral molecule): about {total_valence}. "
            f"Breakdown by element: {breakdown}."
        )
    else:
        text = (
            "Valence electrons could not be estimated because the elements present "
            "are not in the simple main-group valence table."
        )

    if unknown_elements:
        uniq_unknown = ", ".join(sorted(set(unknown_elements)))
        text += f" (Elements not included in this estimate: {uniq_unknown}.)"

    return total_valence, text

# ---------------------------------------------------------
# Main description function
# ---------------------------------------------------------

def describe_molecule(smiles: str, mode: str = "both") -> str:
    """
    Take a SMILES string and return:
    - if mode == "short": just the short summary
    - if mode == "detailed": just the detailed explanation
    - if mode == "both": short + detailed
    """
    x, desc, mol = compute_descriptors(smiles)
    if x is None:
        # desc is actually an error message in this path
        return desc

    # Predict logS (regression)
    logS_pred = float(reg_model.predict(x, verbose=0)[0, 0])

    # Predict solubility class
    sol_probs = sol_model.predict(x, verbose=0)[0]
    sol_label = int(np.argmax(sol_probs))

    # Predict polarity class
    pol_probs = pol_model.predict(x, verbose=0)[0]
    pol_label = int(np.argmax(pol_probs))

    (
        size_sentence,
        tpsa_sentence,
        ring_desc,
        hb_desc,
        polarity_desc,
        sol_desc,
        flex_desc,
        state_guess,
        acid_base_text,
        water_misc,
        organic_misc,
        hazard_text,
        comp_text,
        arom_text,
        role_text,
    ) = interpret_properties(desc, logS_pred, sol_label, pol_label, mol)

    fg_desc = functional_group_text(desc)
    formula = desc["Formula"]

    # 👉 NEW: valence electron estimate
    total_valence, valence_text = valence_electron_info(mol)

    # ---------- Short, middle-school-friendly summary ----------
    short_lines = []
    short_lines.append("=== Short Summary (middle-school friendly) ===")
    short_lines.append(
        f"This molecule has formula {formula} and is described as {size_sentence[8:].strip()}."
    )
    short_lines.append(f"At room temperature, it is {state_guess}")
    short_lines.append(water_misc)
    short_lines.append(organic_misc)
    short_lines.append(
        "Functionally, it contains groups like: "
        + fg_desc.replace("Detected functional group(s): ", "")
    )
    # 👉 NEW: one simple sentence about valence electrons
    short_lines.append(
        f"In terms of the electrons that actually participate in bonding and reactivity, "
        f"it has roughly {total_valence} valence electrons in total (for a neutral molecule)."
    )

    short_text = "\n".join(short_lines)

    # ---------- Detailed, tutor-style explanation ----------
    long_lines = []
    long_lines.append("")
    long_lines.append("=== Detailed Chemistry Explanation ===")
    long_lines.append("")
    long_lines.append("Overview")
    long_lines.append("- " + size_sentence)
    long_lines.append("- " + tpsa_sentence)
    long_lines.append(f"- At room temperature it is {state_guess}")
    long_lines.append(f"- Rough 'role' guess: {role_text}")

    long_lines.append("")
    long_lines.append("Composition & Bonding Character")
    long_lines.append("• " + comp_text)
    long_lines.append("• " + arom_text)
    # 👉 NEW: valence electron breakdown in the detailed section
    long_lines.append("• " + valence_text)

    long_lines.append("")
    long_lines.append("Structure & Functional Groups")
    long_lines.append(ring_desc)
    long_lines.append(f"• {fg_desc}")

    long_lines.append("")
    long_lines.append("Polarity, Hydrogen Bonding & Solubility")
    long_lines.append(hb_desc)
    long_lines.append(polarity_desc)
    long_lines.append(sol_desc)
    long_lines.append(f"• Acid/base behavior: {acid_base_text}")

    long_lines.append("")
    long_lines.append("Solvent Preferences")
    long_lines.append(f"• Water: {water_misc}")
    long_lines.append(f"• Organic solvents: {organic_misc}")

    long_lines.append("")
    long_lines.append("Flexibility & Conformational Behavior")
    long_lines.append(flex_desc)

    long_lines.append("")
    long_lines.append("Safety / Handling (very rough, model-based hints)")
    long_lines.append(hazard_text)

    long_lines.append("")
    long_lines.append(
        "Remember: this system combines machine learning with simple chemistry rules. "
        "It is great for building intuition and explaining trends, but it is NOT a substitute "
        "for experimental data, textbooks, or official safety datasheets."
    )

    detailed_text = "\n".join(long_lines)

    mode = (mode or "both").lower()
    if mode == "short":
        return short_text
    elif mode == "detailed":
        return detailed_text
    else:
        # default: both
        return short_text + "\n" + detailed_text
