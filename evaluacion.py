"""
evaluacion.py — Misma evaluación para todos los modelos, para que la comparación sea justa.
"""
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)

from datos import CLASES


def evaluar(nombre_modelo, y_real, y_pred, guardar_en=None):
    """Imprime accuracy, precision/recall/F1 por clase, dibuja la matriz de confusión 5x5
    y regresa el F1 macro (promedio del F1 de las 5 clases)."""
    exactitud = accuracy_score(y_real, y_pred)
    f1_macro = f1_score(y_real, y_pred, average="macro", zero_division=0)

    print("=" * 55)
    print(f"  {nombre_modelo}")
    print("=" * 55)
    print(f"  Accuracy (Exactitud): {exactitud:.3f} ({exactitud:.1%})")
    print(f"  F1 macro            : {f1_macro:.3f}")
    print("-" * 55)
    print(classification_report(y_real, y_pred, target_names=CLASES, digits=3, zero_division=0))

    matriz = confusion_matrix(y_real, y_pred, labels=range(len(CLASES)))
    ConfusionMatrixDisplay(matriz, display_labels=CLASES).plot(cmap="Blues", colorbar=False)
    plt.title(f"{nombre_modelo} · Acc = {exactitud:.1%} · F1 macro = {f1_macro:.3f}")
    plt.xlabel("Lo que dijo el modelo (Predicción)")
    plt.ylabel("Lo que era de verdad (Real)")
    plt.tight_layout()
    if guardar_en:
        plt.savefig(guardar_en, dpi=200, bbox_inches="tight")
    plt.show()
    return f1_macro
