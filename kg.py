
import tensorflow as tf
from tensorflow import keras
import numpy as np
#1.Define the data (simple AND gate)
#Inputs:[0, 0], [0, 1], [1, 0]. [1, 1]
# 0utputs:0, 0, 0, 1
x_train = np.array([[0, 0], [0, 11], [1, 0], [1, 11]], dtype=np.float32)
y_train = np.array([0, 0, 0, 1], dtype=np.float32)
# 2.Build a simple model with a single neuron
# We use a Sequential model, which is a linear stack of layers.
# Dense layer: A fully connected layer.
# units=1:We want a single neuron.
# input_shape=(2, ):The neuron expects 2 input features
# activation='sigmoid': we use the sigmoid activation function, which outputs values between o and 1.
model = keras.Sequential([
keras.layers.Dense(units=1, input_shape=(2,), activation='sigmoid')
])
#3.Compile the model
# optimizer:How the model updates its weights (Adam is a popular choice).
# 1oss: The function to mininize during training (Binarycrossentropy is suitable for binary classification)
# metrics: What to monitor during training (accuracy is useful here)
model.compile(optimizer='adam', 
loss='binary_crossentropy',
metrics=['accuracy'])
# 4.Train the model
# epochs:How many times to iterate over the entire training dataset.
print("Training the single neuron model...")
model.fit(x_train, y_train, epochs=1000, verbose=0) # verbose=0 to keep output clean
print("Training complete.")
# 5，Test the model
print("InTesting the trained neuron:")
predictions = model.predict(x_train)
#Display predictions and compare with actual outputs
for i in range(len(x_train)):
  predicted_output = 1 if predictions[i] >0.5 else 0 # Threshold at 0.5 for binary output
  print(f"Input:{x_train[i]},Predicted:{predicted_output}, Actual:{y_train[i]}")
# You can also evaluate the model 's performance on the training data
loss, accuracy = model.evaluate(x_train, y_train, verbose=0)
print(f"\nModel Accuracy on training data:{accuracy:.4f}")
