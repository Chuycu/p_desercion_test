
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Entrenamiento
RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5

# Rutas
OUTPUT_DIR = Path("resultados")
OUTPUT_DIR.mkdir(exist_ok=True)

# Umbrales de riesgo
UMBRAL_BAJO  = 0.30
UMBRAL_MEDIO = 0.60

# Variable objetivo
TARGET = "desercion"

# Dimensiones y features
DIMENSIONES = {
    "Académica": [
        "promedio_actual", "ratio_creditos", "caida_rendimiento",
        "asistencia", "reprobaciones", "interaccion_lms",
    ],
    "Socioeconómica": [
        "estrato", "empleo", "ingresos", "apoyo_economico",
    ],
    "Psicológica": [
        "autoeficacia", "motivacion", "ansiedad", "estres_academico",
    ],
    "Integración y Vocacional": [
        "participacion_academica", "redes_sociales", "satisfaccion_programa",
    ],
}

FEATURES = [var for vars_ in DIMENSIONES.values() for var in vars_]

# Dict invertido O(1) — feature → dimensión
FEATURE_A_DIMENSION = {
    v: dim
    for dim, vars_ in DIMENSIONES.items()
    for v in vars_
}

# Razones por categoría — búsqueda O(1)
RAZONES_DESERCION = {
    "Académicas": {
        "ADAPTACIÓN A LA METODOLOGÍA VIRTUAL",
        "ADAPTACIÓN A LA VIDA ACADÉMICA O UNIVERSITARIA",
        "AMBIENTE POCO MOTIVANTE",
        "BAJO RENDIMIENTO ACADÉMICO",
        "DEFICIENCIAS ACADÉMICAS",
        "INCONFORMIDAD CON LA METODOLOGÍA",
        "INSATISFACCIÓN CON EL PROGRAMA",
        "ORIENTACIÓN VOCACIONAL",
    },
    "Económicas": {
        "DISMINUCIÓN DE LOS INGRESOS ECONÓMICOS",
        "DIFICULTADES PARA EL SOSTENIMIENTO DE GASTOS ACADÉMICOS",
        "DIFICULTADES CON EL PAGO DE LA MATRÍCULA",
        "DIFICULTADES EN EL PAGO DEL TRANSPORTE",
        "PÉRDIDA DE EMPLEO O DESEMPLEO",
    },
    "Laborales": {
        "AUMENTO EN LA CARGA LABORAL",
        "CAMBIO DE HORARIO LABORAL",
        "NUEVO EMPLEO",
        "POCA DISPONIBILIDAD PARA ESTUDIAR",
    },
    "Personales": {
        "CAMBIO DE DOMICILIO",
        "CAMBIO DE INSTITUCIÓN UNIVERSITARIA",
        "MATERNIDAD O PATERNIDAD (EMBARAZO)",
        "SITUACIONES DE SALUD (PERSONAL)",
        "SITUACIONES FAMILIARES",
        "TRASLADO PERMANENTE DE DOMICILIO",
        "VIAJE",
    },
    "Institucionales": {
        "DIFICULTAD EN LOS AJUSTES DE LOS HORARIOS DE CLASE",
        "DIFICULTADES CON EL DESPLAZAMIENTO",
        "DIFICULTADES CON EL DOCENTE",
        "ERROR EN LA MATRÍCULA",
        "FALTA DE INTERACCIÓN CON LOS PROFESORES",
        "PROCESOS ADMINISTRATIVOS",
    },
    "Tecnológicas": {
        "ESCASO CONOCIMIENTO DE LAS PLATAFORMAS",
        "INCONFORMIDAD CON EL MANEJO DE LAS PLATAFORMAS DIGITALES",
        "NO DISPONE DE CONECTIVIDAD PARA RECIBIR LAS CLASES",
        "NO DISPONE DE TECNOLOGÍA ADECUADA PARA RECIBIR CLASES",
        "CAPACITACIONES",
    },
}
