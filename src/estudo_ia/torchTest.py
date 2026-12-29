import torch
from torch import nn


x = torch.tensor([[1.0],[2.0],[3.0],[4.0]])
y = torch.tensor([[5.0],[8.0],[11.0],[14.0]])


modelo = nn.Linear(in_features=1, out_features=1)
criterio = nn.MSELoss()
otimizador = torch.optim.SGD(modelo.parameters(), lr=0.05)



for epoca in range(1000):
    previsao = modelo(x)
    erro = criterio(previsao, y)

    otimizador.zero_grad()
    erro.backward()
    otimizador.step()
    
corrida = torch.tensor([[10.0]])
print("por km:", modelo.weight.item())
print("taxa fixa:", modelo.bias.item())
print("10 km custa:", modelo(corrida).item())