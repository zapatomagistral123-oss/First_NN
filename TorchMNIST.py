import numpy as np
import random
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import time

costos = []
accuracies = []
# cargando la data
data = np.load('mnist.npz') 
X_train = torch.from_numpy(data['X_train']).float()
y_train = torch.from_numpy(data['y_train']).long()
X_test  = torch.from_numpy(data['X_test']).float()
y_test  = torch.from_numpy(data['y_test']).long()
# funciones base
def one_hot(y, num_classes=10):
    oh = torch.zeros((len(y), num_classes))
    oh[torch.arange(len(y)), y] = 1
    return oh

def sigmoid(z):
    return torch.relu(z)

def softmax(output):
    e_z = torch.exp(output - torch.max(output, dim=1, keepdim=True).values)
    return e_z / e_z.sum(dim=1, keepdim=True)
# ESTRUCTURA
NeuronasHiddens = 1024
Hiddens = 1
# Tasa de aprendizaje
Lrate = 0.01

# INIALIZACIÓN DE PESOS CON He INITIALIZATION 
fan_in_input = X_train.shape[1]

W1 = torch.randn(NeuronasHiddens, fan_in_input) * (2 / fan_in_input)**0.5

PesosIniciales = [
    torch.randn(NeuronasHiddens, NeuronasHiddens) * (2 / NeuronasHiddens)**0.5
    for i in range(Hiddens-1)
]

BiasIniciales = [
    torch.ones((NeuronasHiddens)) * 0.01
    for i in range(Hiddens)
]

PesosFinales = torch.randn(10, NeuronasHiddens) * (2 / NeuronasHiddens)**0.5

# Añade los grafos a los tensores
W1.requires_grad_()
PesosFinales.requires_grad_()

for i in range(len(PesosIniciales)):
    PesosIniciales[i].requires_grad_()

for i in range(len(BiasIniciales)):
    BiasIniciales[i].requires_grad_()

# Pase frontal
def forward(x, W1, Biases, Pesos, PesosFinales):
    a = sigmoid(x @ W1.T + Biases[0])
    
    for i in range(len(Pesos)):
        a = sigmoid(a @ Pesos[i].T + Biases[i+1])
    
    z_final = a @ PesosFinales.T
    salida = softmax(z_final)
    
    return salida
# Cross entropy para mejor estabilidad
def loss(outputs, respuestas):
    log_probs = torch.log(outputs + 1e-9)  # evitar log(0)
    return -(respuestas * log_probs).sum(dim=1).mean()
# Step simple
def step(W1, Pesos, Biases, PesosFinales, lr):
    with torch.no_grad():
        W1 -= lr * W1.grad
        
        for i in range(len(Pesos)):
            Pesos[i] -= lr * Pesos[i].grad
        
        for i in range(len(Biases)):
            Biases[i] -= lr * Biases[i].grad
        
        PesosFinales -= lr * PesosFinales.grad
# calculo de precisión
def accuracy(outputs, labels):
    preds = torch.argmax(outputs, dim=1)
    return (preds == labels).float().mean()

# Entrenamiento
epochs = 50
batch_size = 100
# loop de entrenamiento
for epoch in range(epochs):
    inicio = time.time()
    
    perm = torch.randperm(len(X_train))
    X_train = X_train[perm]
    y_train = y_train[perm]
    
    total_acc = 0
    total_loss = 0
    batches = 0

    for i in range(0, len(X_train), batch_size):
        x_batch = X_train[i:i+batch_size]
        y_batch = y_train[i:i+batch_size]
        
        y_onehot = one_hot(y_batch)
        
        outputs = forward(x_batch, W1, BiasIniciales, PesosIniciales, PesosFinales)
        
        l = loss(outputs, y_onehot)
        
        l.backward()
        
        step(W1, PesosIniciales, BiasIniciales, PesosFinales, Lrate)
        
        acc = accuracy(outputs, y_batch)
        
        total_acc += acc.item()
        total_loss += l.item()
        batches += 1
        
        W1.grad.zero_()
        PesosFinales.grad.zero_()
        
        for p in PesosIniciales:
            p.grad.zero_()
        for b in BiasIniciales:
            b.grad.zero_()
    
    fin = time.time()
    print(f"Epoch {epoch+1} | Loss: {total_loss/batches:.4f} | Acc: {(total_acc/batches)*100:.2f}% | Time: {fin - inicio:.2f}s")