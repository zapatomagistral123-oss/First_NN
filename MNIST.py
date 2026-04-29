import numpy as np
import random
import sklearn
import time

costos = []
accuracies = []

def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def softmax(output):
    e_z = np.exp(output - np.max(output))
    return e_z / e_z.sum()
data = np.load('mnist.npz')
X_train = data['X_train']
y_train = data['y_train']
X_test  = data['X_test']
y_test  = data['y_test']
def one_hot(y, num_classes=10):
    oh = np.zeros((len(y), num_classes))
    oh[np.arange(len(y)), y] = 1
    return oh

NeuronasHiddens = 396
Hiddens = 1

W1 = (np.random.randn(NeuronasHiddens,len(X_train[0,:]))) * 0.01
PesosIniciales = [(np.random.randn(NeuronasHiddens,NeuronasHiddens)) * 0.01 for i in range(Hiddens-1)]
BiasIniciales = [(np.zeros((NeuronasHiddens))) * 0.01 for i in range(Hiddens)]
PesosFinales = np.random.randn(10,NeuronasHiddens) * 0.01

def forward(ejemplo, Biases, Pesos, PesosFinales):
    activaciones = []
    zs = []
    
    z1 = np.dot(W1, ejemplo) + Biases[0]
    a1 = sigmoid(z1)
    zs.append(z1)
    activaciones.append(a1)
    
    for i in range(Hiddens - 1):
        z = np.dot(Pesos[i], activaciones[-1]) + Biases[i+1]
        a = sigmoid(z)
        zs.append(z)
        activaciones.append(a)
    
    salida = softmax(np.dot(PesosFinales, activaciones[-1]))
    return salida, activaciones, zs

def loss(outputs,respuestas):
    loss = ((outputs - respuestas)**2).mean()
    return loss

def backprop(ejemplo, respuesta, Biases, Pesos, PesosFinales):
    salida, activaciones, zs = forward(ejemplo, Biases, Pesos, PesosFinales)
    
    dL = 2 * (salida - respuesta)
    
    dPesosFinales = np.outer(dL, activaciones[-1])
    
    delta = np.dot(PesosFinales.T, dL) * (activaciones[-1] * (1 - activaciones[-1]))
    
    dPesos = [None] * (Hiddens - 1)
    dBiases = [None] * Hiddens
    
    dBiases[-1] = delta
    
    for i in range(Hiddens - 2, -1, -1):
        dPesos[i] = np.outer(delta, activaciones[i])
        delta = np.dot(Pesos[i].T, delta) * (activaciones[i] * (1 - activaciones[i]))
        dBiases[i] = delta
    
    dW1 = np.outer(delta, ejemplo)
    
    return dW1, dPesos, dBiases, dPesosFinales

def Descent(dW1, dPesos, dBiases, dPesosFinales):
    global W1, PesosIniciales, BiasIniciales, PesosFinales
    W1 = W1 - 0.01 * dW1
    for i in range(len(PesosIniciales)):
        PesosIniciales[i] = PesosIniciales[i] - 0.01 * dPesos[i]
    PesosFinales = PesosFinales - 0.01 * dPesosFinales
    for i in range(len(BiasIniciales)):
        BiasIniciales[i] = BiasIniciales[i] - 0.01 * dBiases[i]


y_train = one_hot(y_train)
printear = 0
coste_acumulado = 0
for epoca in range(10):
    inicio = time.time()
    
    for i in range(len(X_train)):
        output = forward(X_train[i,:],BiasIniciales,PesosIniciales,PesosFinales)
        Coste = loss(output[0],y_train[i,:])
        coste_acumulado += Coste
        propagación = backprop(X_train[i,:],y_train[i,:],BiasIniciales,PesosIniciales,PesosFinales)
        Descent(propagación[0],propagación[1],propagación[2],propagación[3])
        printear += 1
        
        if printear == 2000:
            costo_promedio = round(coste_acumulado / 2000, 4)
            costos.append(costo_promedio)

            correctas = sum(
                np.argmax(forward(X_train[j,:], BiasIniciales, PesosIniciales, PesosFinales)[0]) == np.argmax(y_train[j,:])
                for j in range(0, 2000)
            )
            accuracies.append(correctas / 2000)

            printear = 0
            coste_acumulado = 0
    
    fin = time.time()
    accuracy_display = accuracies[-1] if accuracies else 0.0
    print(f"epoch {epoca+1} done in {fin - inicio:.2f} seconds | Accuracy (aprox): {accuracy_display*100:.2f}%")