"""
Script para entrenar un modelo de clasificación de enfermedades cardíacas.
Usa SelectKBest para selección de características y un clasificador.
"""

import pandas as pd
import pickle
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline


def load_data():
    """Carga el dataset de enfermedades cardíacas."""
    dataset = pd.read_csv("heart_disease.csv")
    y = dataset.pop("target")
    x = dataset.copy()
    # Transformación igual que en el test
    x["thal"] = x["thal"].map(
        lambda val: "normal" if val not in ["fixed", "fixed", "reversible"] else val
    )
    return x, y


def create_pipeline():
    """Crea el pipeline de preprocesamiento y clasificación."""

    # Columnas categóricas y numéricas
    categorical_cols = ["thal"]
    numerical_cols = ["age", "sex", "cp", "trestbps", "chol", "fbs",
                      "restecg", "thalach", "exang", "oldpeak", "slope", "ca"]

    # Preprocesador
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols)
        ]
    )

    # Pipeline completo
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("selector", SelectKBest(score_func=f_classif, k=10)),
        ("classifier", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            random_state=42
        ))
    ])

    return pipeline


def train_and_save():
    """Entrena el modelo y lo guarda en estimator.pickle."""
    # Cargar datos
    x, y = load_data()

    # Crear y entrenar pipeline
    pipeline = create_pipeline()
    pipeline.fit(x, y)

    # Calcular accuracy en entrenamiento
    accuracy = pipeline.score(x, y)
    print(f"Accuracy en entrenamiento: {accuracy:.4f}")

    # Guardar modelo
    with open("estimator.pickle", "wb") as f:
        pickle.dump(pipeline, f)

    print("Modelo guardado en estimator.pickle")
    return pipeline


if __name__ == "__main__":
    train_and_save()
