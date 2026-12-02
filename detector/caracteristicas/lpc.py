import numpy as np

from configuracion import MUESTRAS_POR_VENTANA, ORDEN_LPC
from detector.caracteristicas.senal import cortar_en_ventanas, ventana_hann, ventanas_con_voz
from detector.consola import imprimir_una_vez


def levinson_durbin(autocorrelacion):
    imprimir_una_vez("Resolviendo Levinson-Durbin para los LPC")
    coeficientes = np.zeros((len(autocorrelacion), ORDEN_LPC + 1))
    coeficientes[:, 0] = 1
    error = autocorrelacion[:, 0].copy()
    for i in range(1, ORDEN_LPC + 1):
        reflexion = -(autocorrelacion[:, i] + (coeficientes[:, 1:i] * autocorrelacion[:, i - 1:0:-1]).sum(axis=1)) / error
        coeficientes[:, 1:i] = coeficientes[:, 1:i] + reflexion[:, None] * coeficientes[:, i - 1:0:-1]
        coeficientes[:, i] = reflexion
        error = error * (1 - reflexion ** 2)
    return -coeficientes[:, 1:]


def calcular_lpc(senal):
    imprimir_una_vez("Calculando 16 coeficientes LPC por ventana con voz")
    ventanas = (cortar_en_ventanas(senal) * ventana_hann)[ventanas_con_voz(senal)].double().numpy()
    autocorrelacion = np.stack([(ventanas[:, : MUESTRAS_POR_VENTANA - k] * ventanas[:, k:]).sum(axis=1)
                                for k in range(ORDEN_LPC + 1)], axis=1)
    autocorrelacion[:, 0] *= 1 + 1e-6
    return levinson_durbin(autocorrelacion)
