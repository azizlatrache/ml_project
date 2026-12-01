"""Exécute les étapes du pipeline via des arguments CLI."""

import argparse

import mlflow

from model_pipeline import (MODEL_NAMES, evaluate_model, find_threshold,
                            load_model, prepare_data, save_model, train_model)


def parse_args():
    p = argparse.ArgumentParser(description="Pipeline ML - sortie d'hôpital")
    p.add_argument("--step", choices=["prepare", "train", "evaluate", "all"],
                   default="all", help="Étape à exécuter")
    p.add_argument("--data", default="diabetic_data.csv", help="Chemin du CSV")
    p.add_argument("--model", choices=MODEL_NAMES, default="xgboost",
                   help="Modèle à entraîner")
    p.add_argument("--tune", action="store_true",
                   help="Recherche d'hyperparamètres (xgboost)")
    p.add_argument("--model-path", default="model.joblib", help="Fichier du modèle")
    return p.parse_args()


def main():
    args = parse_args()
    X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.step == "prepare":
        print(f"Train : {X_train.shape} | Test : {X_test.shape}")
        print(f"Taux de transfert (train) : {y_train.mean():.3f}")

    elif args.step in ("train", "all"):
        # MLflow : un seul run pour entraînement + évaluation + sauvegarde
        with mlflow.start_run(run_name=f"{args.model}_tune{args.tune}"):
            model = train_model(X_train, y_train, args.model, tune=args.tune)
            threshold = find_threshold(model, X_train, y_train)
            if args.step == "all":
                evaluate_model(model, X_test, y_test, threshold)
            save_model(model, threshold, args.model_path)

    elif args.step == "evaluate":
        model, threshold = load_model(args.model_path)
        with mlflow.start_run(run_name="evaluate"):
            evaluate_model(model, X_test, y_test, threshold)


if __name__ == "__main__":
    main()
