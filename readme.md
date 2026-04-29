#FirstNeuralNetworks
I made this neural network in numpy to understand the pure basis of this area of ML, and made it in a way that i could easily manipulate the amount of hidden layers and neurons per layer, so i could experiment with it and discover myself the reasons because most simple upgrades that are done to dense neural networks.
Experimenting with it i got that:

some results:
With 1 hidden layer and 32 neurons
epoch 1 done in 19.53 seconds | Accuracy (aprox): 93.45%
epoch 2 done in 19.39 seconds | Accuracy (aprox): 95.50%
epoch 3 done in 19.50 seconds | Accuracy (aprox): 96.70%

With 3 hidden layers and 32 neurons
epoch 1 done in 15.58 seconds | Accuracy (aprox): 11.00%
epoch 2 done in 15.74 seconds | Accuracy (aprox): 11.00%
epoch 3 done in 16.54 seconds | Accuracy (aprox): 11.00%
(vanishing gradient)

This made me realize the problem with using sigmoid as an activation function in the hidden layers because of its derivative being capped at 0.25, making it be really hard for the gradient step to reach the first layers, basically preventing it for learning.

Alongside this, i decided to move the project to pytorch but keeping it at really low level, just to stop calculating backprops manually and also because i will eventually need to learn it anyways.

With this, i also implemented:
Relu as activation function
He initialization: so weights have better and more dynamic sizes
Batches: which the first neural network didnt apply

and accidentally, with this came a great improvement in computational speed, because who would have known the neural network oriented library with the most important optimization technique (batches) works better than unoptimized numpy.

On this torch network i got this results:

1 hidden 32 neurons
Epoch 1 | Loss: 1.1029 | Acc: 72.18% | Time: 0.62s
Epoch 2 | Loss: 0.5055 | Acc: 86.95% | Time: 0.60s
Epoch 3 | Loss: 0.4102 | Acc: 88.87% | Time: 0.50s
(massive increase in performance due to batches and torch, learning speed decreased due to the same reason)

3 hidden 32 neurons
Epoch 1 | Loss: 1.1204 | Acc: 66.38% | Time: 0.52s
Epoch 2 | Loss: 0.4292 | Acc: 87.60% | Time: 0.56s
Epoch 3 | Loss: 0.3401 | Acc: 90.00% | Time: 0.52s
(way less vanishing gradient)

