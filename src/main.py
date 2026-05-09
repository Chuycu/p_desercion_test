from core.logger import log
from core.model_result import ModelResult
from data.loader import cargar_datos
from pipelines.eda import analisis_exploratorio
from pipelines.preprocessing import preprocesar
from pipelines.models import definir_modelos, entrenar_modelos
from pipelines.evaluation import evaluar_todos
from pipelines.selection import seleccionar_mejor_modelo
from pipelines.importance import importancia_variables
from pipelines.alerts import SistemaAlertas
from visualization.plots import visualizar_resultados




class DesertionPipeline:
    def __init__(self, ruta_datos="datos_desercion.csv"):
        self.ruta_datos = ruta_datos
        self.df         = None
        self.resultados = {}
        self.mejor      = None
        self.tabla      = None
        self.df_imp     = None
        self.reporte    = None
        self.alertas    = SistemaAlertas()

    def cargar(self):
        self.df = cargar_datos(self.ruta_datos)
        return self

    def explorar(self):
        analisis_exploratorio(self.df)
        return self

    def preprocesar(self):
        self.X_train, self.X_test, \
        self.y_train, self.y_test, \
        self.scaler, self.imputer = preprocesar(self.df)
        return self

    def entrenar(self):
        self.resultados = entrenar_modelos(definir_modelos(), self.X_train, self.y_train)
        return self

    def evaluar(self):
        self.tabla = evaluar_todos(self.resultados, self.X_test, self.y_test)
        return self

    def seleccionar(self):
        self.mejor = seleccionar_mejor_modelo(self.resultados, self.tabla)
        return self

    def analizar_importancia(self):
        self.df_imp = importancia_variables(self.mejor)
        return self

    def generar_alertas(self):
        self.reporte = self.alertas.generar_reporte(self.mejor, self.X_test)
        return self

    def visualizar(self):
        visualizar_resultados(
            self.tabla, self.df_imp, self.reporte,
            self.X_test, self.y_test, self.mejor.modelo
        )
        return self

    def run(self):
        log.info("=" * 60)
        log.info("  SISTEMA PREDICTIVO DE DESERCIÓN ESTUDIANTIL — ITM")
        log.info("=" * 60)
        return (self
            .cargar()
            .explorar()
            .preprocesar()
            .entrenar()
            .evaluar()
            .seleccionar()
            .analizar_importancia()
            .generar_alertas()
            .visualizar()
        )


if __name__ == "__main__":
    DesertionPipeline("datos_desercion.csv").run()