import csv
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from configuracion import MANIFIESTO, PARTICIONES, PICO_MINIMO
from detector.caracteristicas.senal import cargar_audio, ventanas_con_voz
from detector.consola import imprimir_una_vez

COLUMNAS = ["archivo", "particion", "etiqueta", "generador", "hablante", "hablante_nuevo", "generador_nuevo",
            "frecuencia_original", "duracion", "exclusion"]


def revisar_audio(ruta):
    imprimir_una_vez("Revisando que cada audio sea utilizable")
    try:
        informacion = sf.info(str(ruta))
        senal = cargar_audio(ruta, normalizar_volumen=False)
    except Exception:
        return None, None, "ilegible"
    if informacion.duration < 0.5:
        return informacion.samplerate, informacion.duration, "dura menos de 0.5 s"
    if senal.abs().max() < PICO_MINIMO:
        return informacion.samplerate, informacion.duration, "silencio total"
    if not ventanas_con_voz(cargar_audio(ruta)).any():
        return informacion.samplerate, informacion.duration, "sin ventanas con voz"
    return informacion.samplerate, informacion.duration, ""


def ruta_del_manifiesto(particion=None):
    return MANIFIESTO.with_name(f"manifiesto_{particion}.csv") if particion else MANIFIESTO


def escribir_manifiesto(filas, particion=None):
    print(f"Escribiendo {ruta_del_manifiesto(particion).name}")
    with open(ruta_del_manifiesto(particion), "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)


def unir_manifiestos():
    print("Uniendo los tres manifiestos")
    filas = []
    for particion in PARTICIONES:
        with open(ruta_del_manifiesto(particion), encoding="utf-8") as f:
            filas += list(csv.DictReader(f))
    escribir_manifiesto(filas)


def leer_manifiesto(particion=None):
    print(f"Leyendo manifiesto {particion or 'completo'}")
    with open(ruta_del_manifiesto(particion), encoding="utf-8") as f:
        return [fila for fila in csv.DictReader(f) if not fila["exclusion"]]


def columnas_del_manifiesto():
    print("Convirtiendo el manifiesto en columnas")
    audios = leer_manifiesto()

    def columna(nombre, tipo=str):
        return np.array([tipo(a[nombre]) for a in audios])

    d = SimpleNamespace(
        archivo=columna("archivo"),
        particion=columna("particion"),
        etiqueta=columna("etiqueta", int),
        generador=columna("generador"),
        hablante=columna("hablante", int),
        hablante_nuevo=columna("hablante_nuevo", int) == 1,
        generador_nuevo=columna("generador_nuevo", int) == 1,
        frecuencia_original=columna("frecuencia_original", int),
        duracion=columna("duracion", float),
    )
    d.entrenamiento, d.validacion, d.prueba = d.particion == "train", d.particion == "val", d.particion == "test"
    return d
