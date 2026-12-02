import csv
import random
import re

from configuracion import (CARPETA_DESCARGAS, GENERADORES_NUEVOS, SEMILLA, SINTETICOS_POR_GENERADOR_EN_ENTRENAMIENTO,
                           SINTETICOS_POR_GENERADOR_NUEVO_EN_PRUEBA, SINTETICOS_POR_GENERADOR_VISTO_EN_PRUEBA,
                           URL_HISPASPOOF)
from detector.datos.descarga import descargar


def leer_metadatos(particion):
    print(f"Leyendo metadatos de {particion}")
    descargar(f"{URL_HISPASPOOF}/protocols/{particion}_metadata.csv", CARPETA_DESCARGAS / f"{particion}_metadata.csv")
    filas = []
    with open(CARPETA_DESCARGAS / f"{particion}_metadata.csv", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            generador, hablante = re.match(r"detection_(.+?)_speaker_(\d+)_", fila["filename"]).groups()
            filas.append({"archivo": fila["filename"], "particion": particion, "etiqueta": int(fila["label"]),
                          "generador": generador, "hablante": int(hablante)})
    return filas


def elegir_subconjunto(filas, particion):
    print(f"Eligiendo subconjunto balanceado de {particion}")
    if particion == "val":
        return filas
    azar = random.Random(SEMILLA)
    elegidas = [f for f in filas if f["etiqueta"] == 0]
    for generador in sorted({f["generador"] for f in filas if f["etiqueta"] == 1}):
        del_generador = sorted((f for f in filas if f["generador"] == generador), key=lambda f: f["archivo"])
        if particion == "train":
            cantidad = SINTETICOS_POR_GENERADOR_EN_ENTRENAMIENTO
        elif generador in GENERADORES_NUEVOS:
            cantidad = SINTETICOS_POR_GENERADOR_NUEVO_EN_PRUEBA
        else:
            cantidad = SINTETICOS_POR_GENERADOR_VISTO_EN_PRUEBA
        elegidas += azar.sample(del_generador, min(cantidad, len(del_generador)))
    return sorted(elegidas, key=lambda f: f["archivo"])
