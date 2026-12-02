import numpy as np
import torch
from transformers import WavLMModel

from detector.consola import imprimir_una_vez

wavlm = None


@torch.no_grad()
def capas_de_wavlm(senal):
    imprimir_una_vez("Pasando el audio por las 13 capas de WavLM")
    global wavlm
    if wavlm is None:
        wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base").eval()
    capas = wavlm(senal.unsqueeze(0), output_hidden_states=True).hidden_states
    return np.stack([torch.cat([capa[0].mean(dim=0), capa[0].std(dim=0)]).numpy() for capa in capas])
