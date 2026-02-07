# ruff: noqa esto es para desactivar el linter xd
"""
Actividad 1.7 SKLearn MLOPS
AdaBoost classifier using SKLearn

Equipo:
Luis Daniel Arellano Núñez
Juan Carlos Alonso González
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import classification_report, roc_auc_score

df = pd.read_csv("diabetes.csv")

# Cambiamos el nombre de la columna outcome para que sea target
df = df.rename(columns={'Outcome': 'target'})

# Datos generales del dataset para saber como proceder
print(df.info())

print(df.describe())

print(df.head(5))

# Alguna limpieza de datos por si acaso (Preprocessing)
# se revisan los valores NaN y se reemplazan por 0's
zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df_clean = df.copy()
for col in zero_as_missing:
    df_clean[col] = df_clean[col].replace(0, np.nan)

# SCALERS para hacer fit al dataset más limpios
rename_map = {
    col: f"feature_{i+1}"
    for i, col in enumerate(df.columns)
    if col != 'target'
}
df_to_scale = df_clean.rename(columns=rename_map)

print(df_to_scale.info())