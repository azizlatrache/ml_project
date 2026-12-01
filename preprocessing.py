"""Prétraitement du projet "Diabetes 130-US Hospitals".

Ce fichier est importé par le notebook ET par l'application Flask :
le modèle sauvegardé (model.joblib) fait référence à la classe
FeatureEngineer ci-dessous, il faut donc que ce fichier soit présent
à côté de app.py au moment du chargement.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Colonnes jamais utilisées comme variables explicatives
DROP_COLS = ['encounter_id', 'patient_nbr', 'weight', 'discharge_disposition_id',
             'examide', 'citoglipton', 'readmitted', 'target']

AGE_MAP = {f'[{i}-{i+10})': i + 5 for i in range(0, 100, 10)}

NUM_RAW = ['time_in_hospital', 'num_lab_procedures', 'num_procedures',
           'num_medications', 'number_outpatient', 'number_emergency',
           'number_inpatient', 'number_diagnoses']

ID_COLS = ['admission_type_id', 'admission_source_id']
DIAG_COLS = ['diag_1', 'diag_2', 'diag_3']
FILL_UNKNOWN = ['race', 'payer_code', 'medical_specialty'] + DIAG_COLS
FILL_NON_MESURE = ['max_glu_serum', 'A1Cresult']

# Médicaments : une colonne absente signifie "pas prescrit" -> 'No'
MEDS_ALL = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide',
            'glimepiride', 'acetohexamide', 'glipizide', 'glyburide',
            'tolbutamide', 'pioglitazone', 'rosiglitazone', 'acarbose',
            'miglitol', 'troglitazone', 'tolazamide', 'insulin',
            'glyburide-metformin', 'glipizide-metformin',
            'glimepiride-pioglitazone', 'metformin-rosiglitazone',
            'metformin-pioglitazone']
MED_COLS = ['metformin', 'insulin', 'glipizide', 'glyburide']

# Champs que l'API doit obligatoirement recevoir
REQUIRED_FIELDS = ['gender', 'age'] + ID_COLS + NUM_RAW


def groupe_diag(code):
    """Regroupe un code ICD-9 en grande famille de diagnostics."""
    if pd.isna(code) or code == 'Unknown':
        return 'Unknown'
    code = str(code)
    if code.startswith(('V', 'E')):
        return 'Autre'
    try:
        c = float(code)
    except ValueError:
        return 'Autre'
    if 250 <= c < 251:
        return 'Diabete'
    if 390 <= c <= 459 or c == 785:
        return 'Circulatoire'
    if 460 <= c <= 519 or c == 786:
        return 'Respiratoire'
    if 520 <= c <= 579 or c == 787:
        return 'Digestif'
    if 800 <= c <= 999:
        return 'Traumatisme'
    if 710 <= c <= 739:
        return 'Musculo'
    if 580 <= c <= 629 or c == 788:
        return 'Genito_urinaire'
    if 140 <= c <= 239:
        return 'Tumeur'
    return 'Autre'


def _fill(series, default, missing=('?',)):
    """Remplace NaN et valeurs 'manquantes' (ex: '?') par `default`."""
    s = series.astype(object)
    mask = s.isna() | s.isin(missing)
    return s.where(~mask, default)


def _id_to_str(v):
    """1, 1.0 ou '1' -> '1' (ce sont des catégories, pas des quantités)."""
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return 'Unknown'


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """Transforme une ligne brute (format du CSV) en variables prêtes pour
    l'encodage : gestion des manquants, âge numérique, familles de
    diagnostics, total_visites et nb_med_prescrits."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.raw_columns_ = [c for c in X.columns if c not in DROP_COLS]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).reindex(columns=self.raw_columns_).copy()

        # --- variables numériques ---
        for c in NUM_RAW:
            X[c] = pd.to_numeric(X[c], errors='coerce')
        X['age'] = pd.to_numeric(X['age'].map(lambda a: AGE_MAP.get(a, a)),
                                 errors='coerce')

        # --- variables catégorielles : valeurs par défaut ---
        for c in FILL_UNKNOWN:
            X[c] = _fill(X[c], 'Unknown')
        for c in FILL_NON_MESURE:           # 'None' = analyse non faite
            X[c] = _fill(X[c], 'Non_mesure', missing=('?', 'None'))
        for c in MEDS_ALL:
            if c in X.columns:
                X[c] = _fill(X[c], 'No')
        for c in ID_COLS:
            X[c] = X[c].map(_id_to_str).astype(object)
        autres = [c for c in X.columns
                  if c not in NUM_RAW + ['age'] + ID_COLS + FILL_UNKNOWN
                  + FILL_NON_MESURE + MEDS_ALL]
        for c in autres:                    # gender, change, diabetesMed...
            X[c] = _fill(X[c], 'Unknown')

        # --- nouvelles variables ---
        for c in DIAG_COLS:
            X[c] = X[c].apply(groupe_diag)
        X['total_visites'] = (X['number_outpatient'] + X['number_emergency']
                              + X['number_inpatient'])
        X['nb_med_prescrits'] = (X[MED_COLS] != 'No').sum(axis=1)
        return X
