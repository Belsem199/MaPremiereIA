import torch

x = torch.tensor([1, 2, 3], dtype=torch.float32)
y = torch.tensor([4, 5, 6], dtype=torch.float32)

x = x.to("mps")
y = y.to("mps")

resultat = x + y

print(resultat)
print(resultat.device)