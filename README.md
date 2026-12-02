# Detección de arritmias en latidos de ECG

Clasificamos latidos del dataset **MIT-BIH Arrhythmia** en 5 clases (`N`, `S`, `V`, `F`, `Q`) integrando tres técnicas vistas en el curso:
1. **K-Means** exploratorio (aprendizaje no supervisado, evaluado con *Silhouette Score*).
2. **Árbol de Decisión CART** (modelo base supervisado interpretable).
3. **Red Neuronal — Perceptrón Multicapa (MLP)** (modelo supervisado no lineal).

Como ~83% de los latidos son normales (`N`), demostramos que la *Accuracy* engaña y usamos **F1 macro** como métrica principal, analizando además el efecto del **balanceo de clases**.

## 1. Descargar los datos
1. Entrar a https://www.kaggle.com/shayanfazeli/heartbeat y dar clic en **Download**.
2. Descomprimir y copiar `mitbih_train.csv` y `mitbih_test.csv` a la carpeta `data/`.
   *(Los archivos `ptbdb_*.csv` son de otro dataset; no se usan).*

## 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

## 3. Orden de ejecución de los notebooks
| Notebook | Qué hace | Responsable |
|---|---|---|
| `01_exploracion.ipynb` | Distribución de clases, por qué *Accuracy* engaña, forma de ondas y **K-Means** exploratorio (`Silhouette Score`) | |
| `02_arbol.ipynb` | **Árbol de decisión**: entrenar, ajustar `max_depth`, probar balanceo y evaluar | Esperanza |
| `03_red_neuronal.ipynb` | **Red neuronal (MLP)**: entrenar base, ajustar capas ocultas en validación, comparar con/sin balanceo y graficar curva de pérdida | |
| `04_comparacion.ipynb` | Tabla global (*Accuracy* vs. *F1 macro*), F1 por clase, gráficas para el póster y análisis clínico de errores | |

Cada notebook guarda sus figuras listas para el póster en `figuras/` y sus predicciones en `resultados/`; el notebook `04` reúne todo automáticamente.

## Archivos compartidos
- `datos.py` → `cargar_datos()` regresa `X_train, X_test, y_train, y_test`.
- `evaluacion.py` → `evaluar(nombre, y_real, y_pred, guardar_en=...)` imprime *Accuracy*, reporte por clase, dibuja la matriz de confusión 5×5 y regresa el **F1 macro**.

## Referencias
- Kachuee, M., Fazeli, S. y Sarrafzadeh, M. (2018). *ECG Heartbeat Classification: A Deep Transferable Representation*. arXiv:1805.00794.
- Moody, G. B. y Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology*, 20(3), 45–50. (PhysioNet: https://physionet.org/content/mitdb)
