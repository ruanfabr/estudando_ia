import torch
from torch import nn


palavra = "nome?ruan."
letras = sorted(set(palavra))
codigo = {l: i for i, l in enumerate(letras)}
ids = torch.tensor([codigo[l] for l in palavra])

x = nn.functional.one_hot(ids[:-1], len(letras)).float()
y = ids[1:]


memoria_rnn = nn.GRU(len(letras), 16)
escolhe = nn.Linear(16, len(letras))

criterio = nn.CrossEntropyLoss()
pesos = list(memoria_rnn.parameters()) + list(escolhe.parameters())
otimizador = torch.optim.Adam(pesos, lr=0.01)


for epoca in range(300):
    resumo, _ = memoria_rnn(x)
    previsao = escolhe(resumo)
    erro = criterio(previsao, y)
    
    otimizador.zero_grad()
    erro.backward()
    otimizador.step()

letra = "n"
texto = letra
memoria = None

while letra != "." and len(texto) < 20:
    entrada = nn.functional.one_hot(torch.tensor([codigo[letra]]), len(letras)).float()
    resumo, memoria = memoria_rnn(entrada, memoria)
    letra = letras[escolhe(resumo).argmax().item()]
    texto += letra


# print(x)
# print(y)
print(texto)