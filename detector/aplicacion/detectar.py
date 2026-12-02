import joblib

from configuracion import ARCHIVO_DE_MODELO, CARPETA_MODELOS, RL_WAVLM
from detector.caracteristicas.senal import cargar_audio
from detector.caracteristicas.wavlm import capas_de_wavlm
from detector.modelos.regresion import puntuar_regresion


def detectar(ruta):
    print(f"Analizando {ruta} con {RL_WAVLM}")
    detector = joblib.load(CARPETA_MODELOS / f"{ARCHIVO_DE_MODELO[RL_WAVLM]}.joblib")
    representacion = capas_de_wavlm(cargar_audio(ruta))[detector["capa"]]
    probabilidad = puntuar_regresion(detector["regresion"], detector["escalador"].transform([representacion]))[0]
    print(f"Probabilidad de voz sintética: {probabilidad:.1%}")
    print("Resultado:", "SINTÉTICA" if probabilidad >= detector["umbral"] else "REAL")
