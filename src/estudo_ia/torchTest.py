import torch
from torch import nn


def mseLoss(attempt):
    listaX = [1, 2, 3, 4]
    listaY = [3, 6, 9, 12]

    media = 0
    for x, y in zip(listaX, listaY):
        previsao = attempt * x
        erro = (previsao - y) ** 2
        media = media + erro

    return media / len(listaX)


varW = 0.5
for i in range(10):
    erro_atual = mseLoss(varW)
    erro_teste = mseLoss(varW + 0.01)
    
    # if erro_teste < erro_atual:
    #     varW = varW + 0.1
    # else:
    #     varW = varW - 0.1
    inclinacao = (erro_teste - erro_atual) / 0.01
    varW = varW - 0.2 * inclinacao

    print(i, varW, erro_atual)