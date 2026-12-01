import re

path = "model_pipeline.py"
src = open(path, encoding="utf-8").read()

if "mlflow.active_run" in src:
    raise SystemExit("MLflow déjà présent : rien à faire.")

# 1. Imports + configuration (après la docstring, avant import joblib)
header = '''import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, precision_score, recall_score

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("diabetes_readmission")
'''
if "import mlflow" not in src:
    src = src.replace("import joblib", header + "import joblib", 1)

def sub(old, new):
    global src
    if src.count(old) != 1:
        raise SystemExit(f"Motif introuvable ou multiple :\n{old}")
    src = src.replace(old, new)

# 2. train_model : paramètres généraux
sub('''    pipe = build_pipeline(model_name, y_train)

    if tune and model_name == "xgboost":''',
'''    pipe = build_pipeline(model_name, y_train)

    # MLflow : paramètres généraux
    if mlflow.active_run():
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("tune", tune)
        mlflow.log_param("n_train_rows", len(X_train))

    if tune and model_name == "xgboost":''')

# 3. train_model : meilleurs hyperparamètres
sub('''        print("Meilleur AUC (CV) :", round(search.best_score_, 4))
        return search.best_estimator_''',
'''        print("Meilleur AUC (CV) :", round(search.best_score_, 4))

        # MLflow : meilleurs hyperparamètres + AUC de validation croisée
        if mlflow.active_run():
            mlflow.log_params({k.replace("clf__", ""): v
                               for k, v in search.best_params_.items()})
            mlflow.log_metric("cv_auc", float(search.best_score_))
        return search.best_estimator_''')

# 4. evaluate_model : métriques
sub('''    print(classification_report(y_test, pred))
    return metrics''',
'''    print(classification_report(y_test, pred))

    # MLflow : métriques de test
    if mlflow.active_run():
        mlflow.log_metric("threshold", float(threshold))
        mlflow.log_metric("auc", float(metrics["auc"]))
        mlflow.log_metric("f1", float(metrics["f1"]))
        mlflow.log_metric("accuracy", float(accuracy_score(y_test, pred)))
        mlflow.log_metric("precision", float(precision_score(y_test, pred)))
        mlflow.log_metric("recall", float(recall_score(y_test, pred)))
        tn, fp, fn, tp = metrics["confusion_matrix"].ravel()
        mlflow.log_metrics({"tn": int(tn), "fp": int(fp),
                            "fn": int(fn), "tp": int(tp)})
    return metrics''')

# 5. save_model : artefact + modèle
sub('''    print(f"Modèle sauvegardé : {path}")''',
'''    print(f"Modèle sauvegardé : {path}")

    # MLflow : fichier sauvegardé + modèle (Pipeline sklearn complet)
    if mlflow.active_run():
        mlflow.log_artifact(path)
        mlflow.sklearn.log_model(model, "model")''')

open(path, "w", encoding="utf-8").write(src)
print("Patch appliqué.")
