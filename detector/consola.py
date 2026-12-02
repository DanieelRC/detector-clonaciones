ya_impresos = set()


def imprimir_una_vez(mensaje):
    if mensaje not in ya_impresos:
        ya_impresos.add(mensaje)
        print(mensaje, flush=True)
