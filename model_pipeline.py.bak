"""Pipeline ML modulaire - Diabetes 130-US Hospitals.

Prédit si un patient diabétique sort de l'hôpital à domicile (0)
ou est transféré vers un autre établissement (1).
"""

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from preprocessing import FeatureEngineer

MODEL_NAMES = ("logreg", "rf", "xgboost")


def regrouper_sortie(code):
    """Regroupe les codes de sortie en 4 familles."""
    if code in [1, 6, 8]:
        return "Domicile"
    if code in [2, 3, 4, 5, 22, 23, 24, 27, 28, 29, 30]:
        return "Transfert"
    if code in [11, 13, 14, 19, 20, 21]:
        return "Deces_Hospice"
    return "Autre"


def prepare_data(csv_path, test_size=0.2, random_state=42):
    """Charge le CSV, crée la cible, nettoie les lignes et sépare train/test.

    Le prétraitement des colonnes est fait plus tard, dans le Pipeline
    (classe FeatureEngineer).

    Args:
        csv_path (str): chemin de diabetic_data.csv.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(csv_path)
    if "discharge_disposition_id" not in df.columns:
        raise ValueError("Colonne 'discharge_disposition_id' introuvable.")

    df["target"] = df["discharge_disposition_id"].apply(regrouper_sortie)
    df = df[df["target"].isin(["Domicile", "Transfert"])].copy()
    df["target"] = (df["target"] == "Transfert").astype(int)

    # Un seul séjour par patient : le premier (évite la fuite train/test)
    df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")

    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(X, y, test_size=test_size, stratify=y,
                            random_state=random_state)


def _make_prep(scale):
    """Encodage : nombres (standardisés si scale) + texte en one-hot."""
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough",
         make_column_selector(dtype_include=np.number)),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         make_column_selector(dtype_exclude=np.number))])


def build_pipeline(model_name, y_train):
    """Construit le Pipeline complet : FeatureEngineer -> encodage -> modèle."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Modèle inconnu : {model_name}. Choix : {MODEL_NAMES}")

    if model_name == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        scale = True
    elif model_name == "rf":
        clf = RandomForestClassifier(n_estimators=300, max_depth=15,
                                     class_weight="balanced", n_jobs=-1,
                                     random_state=42)
        scale = False
    else:
        ratio = (y_train == 0).sum() / (y_train == 1).sum()
        clf = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8,
                            scale_pos_weight=ratio, eval_metric="logloss",
                            random_state=42)
        scale = False

    return Pipeline([("fe", FeatureEngineer()),
                     ("prep", _make_prep(scale)),
                     ("clf", clf)])


def train_model(X_train, y_train, model_name="xgboost", tune=False, n_iter=15):
    """Entraîne le modèle choisi (avec recherche d'hyperparamètres si tune=True).

    Returns:
        Pipeline entraîné.
    """
    pipe = build_pipeline(model_name, y_train)

    if tune and model_name == "xgboost":
        param_grid = {
            "clf__n_estimators": [200, 400, 600],
            "clf__max_depth": [3, 5, 7],
            "clf__learning_rate": [0.01, 0.05, 0.1],
            "clf__subsample": [0.7, 0.8, 1.0],
            "clf__colsample_bytree": [0.7, 0.8, 1.0]}
        search = RandomizedSearchCV(pipe, param_grid, n_iter=n_iter,
                                    scoring="roc_auc", cv=3, n_jobs=-1,
                                    random_state=42)
        search.fit(X_train, y_train)
        print("Meilleurs paramètres :", search.best_params_)
        print("Meilleur AUC (CV) :", round(search.best_score_, 4))
        return search.best_estimator_

    pipe.fit(X_train, y_train)
    return pipe


def find_threshold(model, X_train, y_train, cv_splits=5):
    """Choisit le seuil qui maximise le F1 (probas out-of-fold sur le train)."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    oof = cross_val_predict(clone(model), X_train, y_train, cv=cv,
                            method="predict_proba", n_jobs=-1)[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[np.argmax(f1)])


def evaluate_model(model, X_test, y_test, threshold=0.5):
    """Évalue le modèle sur le test. Retourne un dictionnaire de métriques."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "auc": roc_auc_score(y_test, proba),
        "f1": f1_score(y_test, pred),
        "confusion_matrix": confusion_matrix(y_test, pred)}
    print(f"Seuil : {threshold:.3f}")
    print(f"AUC test : {metrics['auc']:.4f} | F1 test : {metrics['f1']:.4f}")
    print("Matrice de confusion :\n", metrics["confusion_matrix"])
    print(classification_report(y_test, pred))
    return metrics


def save_model(model, threshold=0.5, path="model.joblib"):
    """Sauvegarde le Pipeline complet, le seuil et les versions (joblib)."""
    artefact = {
        "model": model,
        "threshold": threshold,
        "input_columns": model.named_steps["fe"].raw_columns_,
        "versions": {"scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__,
                     "pandas": pd.__version__}}
    joblib.dump(artefact, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé. Retourne (model, threshold).

    preprocessing.py doit être présent à côté (classe FeatureEngineer).
    """
    artefact = joblib.load(path)
    print(f"Modèle chargé : {path}")
    return artefact["model"], artefact["threshold"]
