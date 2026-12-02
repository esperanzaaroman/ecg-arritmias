# Detección de arritmias en latidos de ECG

Proyecto final (E3) · Análisis y diseño de algoritmos avanzados (Gpo 601) · Tec de Monterrey

Clasificamos latidos del dataset MIT-BIH Arrhythmia en 5 clases (N, S, V, F, Q)
y comparamos un **árbol de decisión** contra una **red neuronal (MLP)** usando el **F1 macro**.

## 1. Descargar los datos
1. Entrar a https://www.kaggle.com/shayanfazeli/heartbeat y dar clic en **Download**.
2. Descomprimir y copiar `mitbih_train.csv` y `mitbih_test.csv` a la carpeta `data/`.
   (Los `ptbdb_*.csv` son de otro dataset; no se usan.)

## 2. Instalar
```
pip install -r requirements.txt
```

## 3. Orden de los notebooks
| Notebook | Qué hace | Responsable |
|---|---|---|
| `01_exploracion.ipynb` | Cuántos latidos hay por clase y cómo se ve cada clase | |
| `02_arbol.ipynb` | Árbol de decisión: entrenar, ajustar `max_depth`, evaluar | Esperanza |
| `03_red_neuronal.ipynb` | MLP: entrenar, ajustar capas ocultas, evaluar | |
| `04_comparacion.ipynb` | Tabla árbol vs. MLP y análisis de errores | |

Cada notebook de modelo guarda sus predicciones en `resultados/` y sus figuras en `figuras/`;
el `04` las junta.

## Archivos compartidos
- `datos.py` → `cargar_datos()` regresa `X_train, X_test, y_train, y_test`.
- `evaluacion.py` → `evaluar(nombre, y_real, y_pred)` imprime métricas, dibuja la matriz 5×5 y regresa el F1 macro.

## Referencias
- Kachuee, M., Fazeli, S. y Sarrafzadeh, M. (2018). *ECG Heartbeat Classification: A Deep Transferable Representation*. arXiv:1805.00794.
- Moody, G. B. y Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology*, 20(3), 45–50. (PhysioNet: https://physionet.org/content/mitdb)
