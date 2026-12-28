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


varW = torch.tensor(0.5, requires_grad=True)
lr = 0.05

for i in range(50):
    erro = mseLoss(varW)
    erro.backward()
    
    with torch.no_grad():
        varW -= lr * varW.grad

    varW.grad.zero_()

    print(i, varW.item(), erro.item())