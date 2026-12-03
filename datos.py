"""
datos.py — Carga del dataset MIT-BIH Arrhythmia (versión de Kaggle).

Fuente: https://www.kaggle.com/shayanfazeli/heartbeat
Archivos necesarios en la carpeta data/: mitbih_train.csv y mitbih_test.csv

Cada fila es UN latido:
  - columnas 0 a 186  -> X: altura de la señal ECG en 187 momentos seguidos (ya normalizada de 0 a 1)
  - columna 187       -> y: clase del latido (0=N, 1=S, 2=V, 3=F, 4=Q)
"""
from pathlib import Path

import pandas as pd

CLASES = ["N", "S", "V", "F", "Q"]  # el índice de la lista es el número de la clase
CARPETA_DATOS = Path(__file__).resolve().parent / "data"


def cargar_datos(carpeta=CARPETA_DATOS):
    """Regresa X_train, X_test, y_train, y_test listos para sklearn."""
    carpeta = Path(carpeta)
    train = pd.read_csv(carpeta / "mitbih_train.csv", header=None)
    test = pd.read_csv(carpeta / "mitbih_test.csv", header=None)
    ruta_train = carpeta / "mitbih_train.csv"
    ruta_test = carpeta / "mitbih_test.csv"

    if not ruta_train.exists() or not ruta_test.exists():
        raise FileNotFoundError(
            "No se encontraron mitbih_train.csv y mitbih_test.csv en la carpeta 'data/'.\n"
            "Descárgalos de https://www.kaggle.com/shayanfazeli/heartbeat y cópialos en data/."
        )

    train = pd.read_csv(ruta_train, header=None)
    test = pd.read_csv(ruta_test, header=None)

    X_train = train.iloc[:, :187].values           # todas las filas, columnas 0-186
    y_train = train.iloc[:, 187].astype(int).values  # todas las filas, columna 187
    X_test = test.iloc[:, :187].values
    y_test = test.iloc[:, 187].astype(int).values
    return X_train, X_test, y_train, y_test

