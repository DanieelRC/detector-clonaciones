import sys

from configuracion import PARTICIONES
from detector.aplicacion.detectar import detectar
from detector.aplicacion.interfaz import abrir_ventana, analizar_en_consola
from detector.caracteristicas.extraer import extraer_todo
from detector.datos.preparar import preparar_todo
from detector.evaluacion.evaluar import evaluar
from detector.evaluacion.graficas import dibujar_graficas
from detector.modelos.entrenar import entrenar

USO = """Uso: python main.py <etapa>

  preparar [particion]   1. descarga HISPASpoof, elige los audios y escribe el manifiesto
  extraer  [particion]   2. convierte cada audio en números: WavLM, LFCC y LPC
  entrenar               3. entrena los cinco detectores y el control
  evaluar                4. mide EER, AUC y exactitud y compara los detectores
  graficas               5. dibuja las figuras
  todo                   las cinco etapas en orden

  detectar <audio.wav>   analiza un audio con WavLM + RL
  interfaz [--consola]   analiza un audio de prueba al azar con los cinco detectores y votación"""


def ejecutar_todo():
    preparar_todo(PARTICIONES)
    extraer_todo(PARTICIONES)
    entrenar()
    evaluar()
    dibujar_graficas()


def interfaz(argumentos):
    if "--consola" in argumentos:
        analizar_en_consola()
    else:
        abrir_ventana()


ETAPAS = {
    "preparar": lambda argumentos: preparar_todo(argumentos or PARTICIONES),
    "extraer": lambda argumentos: extraer_todo(argumentos or PARTICIONES),
    "entrenar": lambda argumentos: entrenar(),
    "evaluar": lambda argumentos: evaluar(),
    "graficas": lambda argumentos: dibujar_graficas(),
    "todo": lambda argumentos: ejecutar_todo(),
    "detectar": lambda argumentos: detectar(argumentos[0]) if argumentos else sys.exit(USO),
    "interfaz": interfaz,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ETAPAS:
        sys.exit(USO)
    ETAPAS[sys.argv[1]](sys.argv[2:])
