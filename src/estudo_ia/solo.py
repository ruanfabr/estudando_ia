import torch
from torch import nn


palavra = "ruan"
letras = sorted(set(palavra))
listaLetras = {l: i for i, l in enumerate(letras)}
listaTorch = torch.tensor([listaLetras[l] for l in listaLetras])

x = nn.functional.one_hot(listaLetras[:-1], len(letras)).float()
y = listaLetras[1:]

resumoSize = 16
memoria_rnn = nn.GRU(len(letras), resumoSize)
escolhe = nn.Linear(resumoSize, len(letras))

criterio = nn.CrossEntropyLoss()
pesos = list(memoria_rnn.parameters()) + list(escolhe.parameters())
otimizador = torch.optim.Adam(pesos, lr=0.01)