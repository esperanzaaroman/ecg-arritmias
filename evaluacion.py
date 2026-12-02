"""
evaluacion.py — Misma evaluación para todos los modelos, para que la comparación sea justa.
"""
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)

from datos import CLASES


def evaluar(nombre_modelo, y_real, y_pred, guardar_en=None):
    """Imprime precision/recall/F1 por clase, dibuja la matriz de confusión 5x5
    y regresa el F1 macro (promedio del F1 de las 5 clases)."""
    print(f"===== {nombre_modelo} =====")
    print(classification_report(y_real, y_pred, target_names=CLASES, digits=3, zero_division=0))

    f1_macro = f1_score(y_real, y_pred, average="macro")
    matriz = confusion_matrix(y_real, y_pred, labels=range(len(CLASES)))
    ConfusionMatrixDisplay(matriz, display_labels=CLASES).plot(cmap="Blues", colorbar=False)
    plt.title(f"{nombre_modelo} · F1 macro = {f1_macro:.3f}")
    plt.xlabel("Lo que dijo el modelo")
    plt.ylabel("Lo que era de verdad")
    if guardar_en:
        plt.savefig(guardar_en, dpi=200, bbox_inches="tight")
    plt.show()
    return f1_macro
