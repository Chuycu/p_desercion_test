# 🎓 Sistema Predictivo de Alerta Temprana de Deserción Estudiantil
> Instituto Tecnológico Metropolitano (ITM)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/status-activo-green)

---

## 📋 Descripción

Sistema de machine learning para detección temprana de estudiantes en riesgo
de deserción. Combina variables académicas, socioeconómicas, psicológicas y
vocacionales para generar alertas accionables por nivel de riesgo.

---

## ⚡ Instalación

```bash
# 1. Clonar el repo
git clone https://github.com/itm/desercion.git
cd desercion

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Correr el pipeline
python src/main.py
```

---

## 🔧 Flujo de Desarrollo

```
Colab (equipo trabaja)
↓ push .ipynb
GitHub
↓ detecta cambio
GitHub Actions
↓ convert.py → genera src/ y README.md
↓ pytest tests/
↓ python src/main.py
Streamlit Cloud
↓ muestra alertas actualizadas
```

---

## 🏗️ Infraestructura

| Capa | Herramienta | Rol |
|------|-------------|-----|
| Desarrollo | Google Colab | Trabajo del equipo |
| Versión | GitHub | Repositorio central |
| CI/CD | GitHub Actions | Conversión + tests + pipeline |
| Visualización | Streamlit Cloud | Dashboard institucional |

---

## 🚨 Niveles de Riesgo

| Nivel | Probabilidad | Acción |
|-------|-------------|--------|
| 🟢 BAJO | < 30% | Seguimiento semestral estándar |
| 🟡 MEDIO | 30%–60% | Citar a tutoría en las próximas 2 semanas |
| 🔴 ALTO | ≥ 60% | Activar protocolo de acompañamiento inmediato |

---

## 📦 Dependencias

```
numpy
pandas
scikit-learn
matplotlib
seaborn
streamlit
```

---

## 📁 Outputs

```
resultados/
├── reporte_alertas.csv        ← id, probabilidad, nivel, acción
├── importancia_variables.csv  ← rank, variable, importancia, dimensión
└── panel_resultados.png       ← panel 6 gráficos institucionales
```

---

<!-- MODULOS_INICIO -->
## 🧩 Módulos

## `core/config`

Configuración global del sistema. Define todas las constantes, umbrales, dimensiones y estructuras de datos que usan los demás módulos.

**Constantes:**
- `RANDOM_STATE` — semilla de aleatoriedad para reproducibilidad
- `TEST_SIZE` — proporción del conjunto de test (20%)
- `CV_FOLDS` — número de folds para validación cruzada
- `UMBRAL_BAJO` — probabilidad < 30% → riesgo BAJO
- `UMBRAL_MEDIO` — probabilidad < 60% → riesgo MEDIO, ≥ 60% → ALTO
- `TARGET` — variable objetivo (`desercion`)

**Estructuras:**
- `DIMENSIONES` — dict de listas agrupadas por dimensión académica, socioeconómica, psicológica y vocacional
- `FEATURES` — lista plana de todos los features en orden
- `FEATURE_A_DIMENSION` — dict invertido para búsqueda O(1) de dimensión por feature
- `RAZONES_DESERCION` — dict de sets agrupados por categoría para búsqueda O(1)

## `core/logger`

Configura el sistema de logging centralizado del proyecto.
Todos los módulos importan `log` desde aquí para mantener un formato uniforme.

**Formato:** `LEVEL | mensaje`

**Uso:**
```python

## `core/model_result`

Dataclass que encapsula el resultado de un modelo entrenado.
Reemplaza los dicts anidados por una estructura tipada y con métodos propios.

**Atributos:**
- `nombre` — identificador del modelo
- `modelo` — objeto sklearn entrenado
- `cv_auc_mean` — AUC-ROC promedio en validación cruzada
- `cv_auc_std` — desviación estándar del AUC-ROC

**Métodos:**
- `predecir(X)` — retorna predicciones binarias
- `probabilidad(X)` — retorna probabilidades de deserción (0–1)

## `data/loader`

Carga el dataset institucional desde CSV y valida su estructura mínima.
Si el archivo no existe, genera automáticamente un dataset sintético.

**Flujo:**
1. Busca el CSV en la ruta indicada
2. Si no existe → llama a `generar_datos_sinteticos()`
3. Si existe → valida que tenga todas las columnas requeridas
4. Lanza `ValueError` si faltan columnas

**Función principal:**
- `cargar_datos(ruta)` → `pd.DataFrame`

## `data/synthetic`

Genera un dataset sintético de 1,500 estudiantes para pruebas del pipeline.
Las distribuciones emulan patrones reales de deserción universitaria con ~30% de tasa de deserción (referencia SPADIES).

**Dimensiones simuladas:**
- Académica — promedio, asistencia, reprobaciones, LMS
- Socioeconómica — estrato, empleo, ingresos
- Psicológica — motivación, ansiedad, autoeficacia
- Integración — satisfacción, participación

**Función principal:**
- `generar_datos_sinteticos(n)` → `pd.DataFrame`

## `pipeline/eda`

Análisis exploratorio del dataset. Genera estadísticas descriptivas por dimensión,
distribución de la variable objetivo y detección de valores faltantes.

**Output en consola:**
- Distribución No/Sí deserción y tasa porcentual
- `describe()` por cada dimensión
- Reporte de valores faltantes si existen

**Función principal:**
- `analisis_exploratorio(df)` → `None`

## `pipeline/preprocessing`

Preprocesa el dataset aplicando imputación por mediana, estandarización
y división estratificada 80/20.

**Pasos:**
1. Imputación — reemplaza valores faltantes con la mediana de cada feature
2. Escalado — estandariza con `StandardScaler` (media 0, desviación 1)
3. Split — división estratificada para preservar proporción de desertores

**Función principal:**
- `preprocesar(df)` → `X_train, X_test, y_train, y_test, scaler, imputer`

## `pipeline/models`

Define y entrena los tres modelos del sistema con validación cruzada
estratificada (k=5). Retorna objetos `ModelResult` tipados.

**Modelos:**
- `Regresión Logística` — baseline interpretable, análisis de coeficientes
- `Random Forest` — captura interacciones no lineales, importancia Gini
- `Gradient Boosting` — máxima capacidad predictiva, patrones sutiles

**Criterio de comparación:** AUC-ROC promedio en CV

**Funciones:**
- `definir_modelos()` → `dict`
- `entrenar_modelos(modelos, X_train, y_train)` → `dict[str, ModelResult]`

## `pipeline/evaluation`

Evalúa cada modelo sobre el conjunto de test y genera una tabla comparativa.

**Métricas calculadas:**
- `Accuracy` — proporción de predicciones correctas
- `Precision` — de los predichos desertores, cuántos lo son realmente
- `Recall` — de los desertores reales, cuántos fueron detectados ← crítico
- `F1` — balance Precision-Recall
- `AUC-ROC` — discriminación global del modelo

**Funciones:**
- `evaluar_modelo(result, X_test, y_test)` → `dict`
- `evaluar_todos(resultados, X_test, y_test)` → `pd.DataFrame`

## `pipeline/selection`

Selecciona el mejor modelo según criterio de mayor Recall en test.

**Justificación del criterio:**
En alertas tempranas es preferible un falso positivo (intervenir sin necesidad)
que un falso negativo (perder un desertor real sin intervenir).

**Función principal:**
- `seleccionar_mejor_modelo(resultados, tabla)` → `ModelResult`

## `pipeline/importance`

Extrae y ordena las variables más predictivas del modelo ganador.
Usa `FEATURE_A_DIMENSION` para asignar dimensión en O(1).

**Compatibilidad:**
- Random Forest / Gradient Boosting → `feature_importances_` (Gini)
- Regresión Logística → `|coef_|` absoluto

**Output:**
- Top 10 en consola
- `importancia_variables.csv` en `resultados/`

**Función principal:**
- `importancia_variables(result)` → `pd.DataFrame`

## `pipeline/alerts`

Clasifica cada estudiante en nivel de riesgo y genera el reporte institucional.
Implementado como clase para permitir configuración de umbrales en runtime.

**Niveles y acciones:**
| Nivel | Probabilidad | Acción |
|-------|-------------|--------|
| BAJO  | < 30%       | Seguimiento semestral estándar |
| MEDIO | 30% – 60%   | Citar a tutoría en 2 semanas |
| ALTO  | ≥ 60%       | Activar protocolo inmediato |

**Output:**
- `reporte_alertas.csv` en `resultados/`

**Clase:** `SistemaAlertas`
- `clasificar(prob)` → `str`
- `generar_reporte(result, X_test)` → `pd.DataFrame`

## `visualization/plots`

Genera el panel institucional de 6 gráficos exportado como PNG.

**Gráficos:**
1. Comparativa de métricas entre modelos
2. Top 10 variables predictivas por dimensión
3. Distribución de niveles de riesgo (pie)
4. Curva ROC del mejor modelo
5. Matriz de confusión
6. Distribución de probabilidades por clase

**Output:**
- `panel_resultados.png` en `resultados/`

**Función principal:**
- `visualizar_resultados(tabla, df_imp, reporte, X_test, y_test, modelo)` → `None`

## `main`

Orquestador del pipeline completo. Implementado como clase con patrón
de encadenamiento fluido para que cada etapa sea independiente y testeable.

**Uso:**
```python
DesertionPipeline("datos_desercion.csv").run()
```

**Etapas encadenadas:**
1. `cargar()` — carga el dataset
2. `explorar()` — EDA
3. `preprocesar()` — imputación y escalado
4. `entrenar()` — entrena los 3 modelos
5. `evaluar()` — métricas en test
6. `seleccionar()` — elige el mejor por Recall
7. `analizar_importancia()` — top 10 features
8. `generar_alertas()` — reporte institucional
9. `visualizar()` — panel de gráficos

<!-- MODULOS_FIN -->

---

> Generado automáticamente desde `notebooks/desercion_itm.ipynb`