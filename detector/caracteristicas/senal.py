import soundfile as sf
import torch
import torchaudio.functional as F

from configuracion import (ENERGIA_MINIMA_VENTANA, FRECUENCIA, MUESTRAS_POR_VENTANA, PICO_DESEADO, PICO_MINIMO,
                           SALTO_ENTRE_VENTANAS, SEGUNDOS_MAXIMOS)
from detector.consola import imprimir_una_vez

ventana_hann = torch.hann_window(MUESTRAS_POR_VENTANA)


def cargar_audio(ruta, normalizar_volumen=True):
    imprimir_una_vez("Cargando audio: mono, 16 kHz, máximo 4 s")
    datos, frecuencia_original = sf.read(ruta, dtype="float32", always_2d=True)
    senal = torch.from_numpy(datos.mean(axis=1))
    if frecuencia_original != FRECUENCIA:
        senal = F.resample(senal, frecuencia_original, FRECUENCIA)
    senal = senal[: SEGUNDOS_MAXIMOS * FRECUENCIA]
    senal = senal - senal.mean()
    pico = senal.abs().max()
    if normalizar_volumen and pico >= PICO_MINIMO:
        senal = senal * (PICO_DESEADO / pico)
    return senal


def cortar_en_ventanas(senal):
    imprimir_una_vez("Cortando la señal en ventanas de 20 ms")
    return senal.unfold(0, MUESTRAS_POR_VENTANA, SALTO_ENTRE_VENTANAS)


def energia_de_cada_ventana(ventanas):
    imprimir_una_vez("Midiendo la energía de cada ventana")
    return ventanas.pow(2).mean(dim=1).sqrt()


def ventanas_con_voz(senal):
    imprimir_una_vez("Marcando las ventanas con voz")
    return energia_de_cada_ventana(cortar_en_ventanas(senal)) >= ENERGIA_MINIMA_VENTANA


def proporcion_de_silencio(senal):
    imprimir_una_vez("Midiendo la proporción de silencio")
    energia = energia_de_cada_ventana(cortar_en_ventanas(senal))
    return float((energia < 0.01 * energia.max()).float().mean())
