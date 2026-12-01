import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

MODEL_PATH = "model.joblib"

app = FastAPI(title="Churn Prediction API")

try:
    artifact = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    if isinstance(artifact, dict):
        print("Clés trouvées :", list(artifact.keys()))
except Exception as e:
    artifact = None
    print(f"Erreur de chargement : {e}")


@app.post("/predict")
def predict(features: dict):
    if artifact is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé. Vérifiez MODEL_PATH.")
    try:
        df = pd.DataFrame([features])

        if isinstance(artifact, dict):
            model = artifact["model"]          # adaptez la clé
            scaler = artifact.get("scaler")    # adaptez/supprimez si absent
            # TODO : appliquer ici le même prétraitement qu'à l'entraînement
            # (encodage de Geography et Gender, puis scaling)
            X = scaler.transform(df) if scaler is not None else df
        else:
            model = artifact
            X = df

        prediction = model.predict(X)
        return {"prediction": int(prediction[0])}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {e}")         
