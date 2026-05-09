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
<!-- MODULOS_FIN -->

---

> Generado automáticamente desde `notebooks/desercion_itm.ipynb`