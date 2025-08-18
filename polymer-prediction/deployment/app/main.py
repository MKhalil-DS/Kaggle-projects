from fastapi import FastAPI
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
import joblib

# import models and features
TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]
RF_models = {}
for target in TARGETS:
    filename = "app/models/RF_model_" + target + ".joblib"
    RF_models[target] = joblib.load(filename)

filename = "app/models/drop_features_dict.joblib"
columns_to_drop = joblib.load(filename)


def get_mol(smiles):
    """return mol from SMILES string"""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return mol


# functions
def comp_basic_features(smiles):
    """compute some basic features of the molecule"""
    smiles = str(smiles)
    basic_features = {
        "smiles_length": len(smiles),
        "carbon_count": smiles.count("C"),
        "nitrogen_count": smiles.count("N"),
        "oxygen_count": smiles.count("O"),
        "sulfur_count": smiles.count("S"),
        "phosphorus_count": smiles.count("P"),
        "fluorine_count": smiles.count("F"),
        "chlorine_count": smiles.count("Cl"),
        "bromine_count": smiles.count("Br"),
        "double_bonds": smiles.count("="),
        "triple_bonds": smiles.count("#"),
        "rings": smiles.count("("),
        "aromatic_c": smiles.count("c"),
        "aromatic_n": smiles.count("n"),
        "aromatic_o": smiles.count("o"),
        "branches": smiles.count("["),
    }
    return basic_features


def process_input(smiles):
    """function to process the input, generate features, and predict properties"""
    mol = get_mol(smiles)
    if mol is None:
        return {
            "check": "invalid",
            "Tg": None,
            "FFV": None,
            "Tc": None,
            "Density": None,
            "Rg": None,
        }

    # extract descriptors
    basic_desc = comp_basic_features(smiles)
    descriptors = Descriptors.CalcMolDescriptors(mol)

    # create dataframes
    df = pd.DataFrame({"SMILES": str(smiles)}, index=[0])
    basic_desc_df = pd.DataFrame(basic_desc, index=[0])
    descriptors_df = pd.DataFrame(descriptors, index=[0])
    desc_df = df.join(basic_desc_df).join(descriptors_df)

    # drop columns
    target_dfs = {}
    for target in TARGETS:
        target_dfs[target] = desc_df.copy()
        target_dfs[target] = target_dfs[target].drop(columns_to_drop[target], axis=1)

    # predict target variables
    y_pred = {"check": "valid"}
    for target in TARGETS:
        target_dfs[target] = target_dfs[target].drop(["SMILES"], axis=1)
        try:
            y_pred[target] = RF_models[target].predict(target_dfs[target])
            # format output
            y_pred[target] = round(float(y_pred[target][0]), 4)
        except Exception:
            y_pred[target] = np.nan

    return y_pred


# create FastAPI object
app = FastAPI()


# API operations
@app.get("/")
def health_check():
    return {"health_check": "OK"}


@app.get("/info")
def info():
    return {
        "name": "polymer-properties",
        "description": "API for predicting five key polymer properties based on the molecular structure.",
    }


@app.get("/submit")
def submit(query: str):
    return process_input(query)
