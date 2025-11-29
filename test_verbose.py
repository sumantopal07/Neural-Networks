import src.mnist_loader as mnist_loader
import src.network as network

print("Loading data...")
training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
print("Data loaded.")

print("\n" + "="*70)
print("CREATING NETWORK WITH VERBOSE MODE")
print("="*70)

# Create network with verbose=True to see detailed logging
net = network.Network([784, 30, 10], verbose=True)

# Train with verbose logging - you'll see everything!
net.SGD(training_data, 1, 10, 3.0, test_data=test_data)

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
