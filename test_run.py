import src.mnist_loader as mnist_loader
import src.network as network
import src.network2 as network2

print("Loading data...")
training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
print("Data loaded.")

print("Testing network.py...")
net = network.Network([784, 30, 10], verbose=True)  # Enable verbose logging
net.SGD(training_data, 1, 10, 3.0, test_data=test_data)
print("network.py passed.")

print("Testing network2.py...")
net2 = network2.Network([784, 30, 10], cost=network2.CrossEntropyCost)
net2.SGD(training_data, 1, 10, 0.5,
         lmbda = 5.0,
         evaluation_data=validation_data,
         monitor_evaluation_accuracy=True,
         monitor_evaluation_cost=True,
         monitor_training_accuracy=True,
         monitor_training_cost=True)
print("network2.py passed.")
