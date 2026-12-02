import torch
import torchaudio.functional as F

from configuracion import COEFICIENTES_LFCC, FILTROS_LINEALES, FRECUENCIA, PUNTOS_FFT
from detector.caracteristicas.senal import cortar_en_ventanas, ventana_hann, ventanas_con_voz
from detector.consola import imprimir_una_vez

banco_de_filtros_lineales = F.linear_fbanks(PUNTOS_FFT // 2 + 1, 0.0, FRECUENCIA / 2, FILTROS_LINEALES, FRECUENCIA)
matriz_dct = F.create_dct(COEFICIENTES_LFCC, FILTROS_LINEALES, "ortho")


def calcular_lfcc(senal):
    imprimir_una_vez("Calculando 60 coeficientes LFCC por ventana")
    ventanas = cortar_en_ventanas(senal) * ventana_hann
    espectro = torch.fft.rfft(ventanas, n=PUNTOS_FFT).abs().pow(2)
    energia_por_banda = (espectro @ banco_de_filtros_lineales).clamp_min(1e-10)
    coeficientes = (10 * torch.log10(energia_por_banda)) @ matriz_dct
    velocidad = F.compute_deltas(coeficientes.T)
    aceleracion = F.compute_deltas(velocidad)
    return torch.cat([coeficientes.T, velocidad, aceleracion]).T.numpy()


def lfcc_con_voz(senal):
    imprimir_una_vez("Calculando LFCC solo de ventanas con voz")
    return calcular_lfcc(senal)[ventanas_con_voz(senal).numpy()]
