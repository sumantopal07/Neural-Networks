"""
network_explained.py
~~~~~~~~~~~~~~~~~~~~

HEAVILY COMMENTED VERSION OF network.py
Line-by-line explanation of how the neural network works.

This implements a feedforward neural network that learns to recognize 
handwritten digits using stochastic gradient descent and backpropagation.
"""

#### Libraries
import random  # For shuffling training data randomly
import numpy as np  # For fast matrix/vector operations


class Network(object):
    """
    Represents a feedforward neural network.
    
    A neural network is made of layers of neurons. Information flows 
    forward from input → hidden layers → output.
    """

    def __init__(self, sizes, verbose=False):
        """
        Initialize the neural network.
        
        Args:
            sizes: List of integers. Each integer is the number of neurons 
                   in that layer.
                   Example: [784, 30, 10] means:
                   - Layer 0 (input): 784 neurons (28×28 pixels)
                   - Layer 1 (hidden): 30 neurons
                   - Layer 2 (output): 10 neurons (digits 0-9)
            verbose: If True, print detailed logs during training
        
        What happens:
        1. Store the network architecture
        2. Randomly initialize weights and biases
        """
        # Store verbose flag
        self.verbose = verbose
        
        # Store how many layers we have
        # Example: [784, 30, 10] → num_layers = 3
        self.num_layers = len(sizes)
        
        # Store the layer sizes
        self.sizes = sizes
        
        if self.verbose:
            print("\n" + "="*70)
            print("INITIALIZING NEURAL NETWORK")
            print("="*70)
            print(f"Architecture: {sizes}")
            print(f"Total layers: {self.num_layers}")
            print(f"  - Input layer: {sizes[0]} neurons")
            for i, size in enumerate(sizes[1:-1], 1):
                print(f"  - Hidden layer {i}: {size} neurons")
            print(f"  - Output layer: {sizes[-1]} neurons")
        
        # Create random biases for all layers EXCEPT the input layer
        # Why skip input? Biases only affect computation of later layers
        # sizes[1:] = [30, 10] → creates biases for hidden and output layers
        # Each bias is a column vector (y, 1) where y is neurons in that layer
        # np.random.randn generates random numbers from normal distribution
        self.biases = [np.random.randn(y, 1) for y in sizes[1:]]
        
        # Create random weights for connections between layers
        # zip(sizes[:-1], sizes[1:]) pairs up consecutive layers:
        #   → [(784, 30), (30, 10)]
        # For each pair (x, y), create a matrix of shape (y, x)
        # Why (y, x) not (x, y)? Makes matrix multiplication easier later!
        # Weight matrix w[j][k] = weight from neuron k in prev layer 
        #                         to neuron j in current layer
        self.weights = [np.random.randn(y, x)
                        for x, y in zip(sizes[:-1], sizes[1:])]
        
        if self.verbose:
            print("\nWeight matrices created:")
            for i, w in enumerate(self.weights):
                print(f"  Layer {i} → {i+1}: {w.shape} ({w.shape[0] * w.shape[1]:,} weights)")
            total_weights = sum(w.shape[0] * w.shape[1] for w in self.weights)
            total_biases = sum(b.shape[0] for b in self.biases)
            print(f"\nTotal parameters: {total_weights + total_biases:,}")
            print(f"  - Weights: {total_weights:,}")
            print(f"  - Biases: {total_biases:,}")
            print("="*70 + "\n")


    def feedforward(self, a, show_details=False):
        """
        Compute the network's output for a given input.
        
        This is how the network "thinks" - it processes the input through
        all layers to produce an output.
        
        Args:
            a: Input vector (column vector shape (n, 1))
               For MNIST: (784, 1) representing pixel values
            show_details: If True, print calculation details
        
        Returns:
            Output vector (column vector)
            For MNIST: (10, 1) with confidence for each digit
        
        The math: a' = σ(w·a + b)
        - w·a: Matrix multiply weights times activations
        - +b: Add bias
        - σ(): Apply sigmoid function (squashes to 0-1 range)
        """
        if show_details:
            print("\n  📊 FEEDFORWARD CALCULATION:")
            print(f"    Input shape: {a.shape}")
            print(f"    Input range: [{a.min():.3f}, {a.max():.3f}]")
        
        # Loop through each layer's biases and weights together
        # zip(self.biases, self.weights) pairs them up:
        #   → [(biases_layer1, weights_layer1), (biases_layer2, weights_layer2)]
        for layer_idx, (b, w) in enumerate(zip(self.biases, self.weights)):
            # Step 1: Multiply weights by current activations
            # np.dot(w, a) performs matrix multiplication
            z = np.dot(w, a) + b  # Weighted input
            
            # Step 2: Apply sigmoid activation function
            # sigmoid() converts each value to 0-1 range
            # This becomes the activation (output) of this layer
            a = sigmoid(z)
            
            if show_details:
                print(f"\n    Layer {layer_idx + 1}:")
                print(f"      Weight shape: {w.shape}")
                print(f"      z = w·a + b range: [{z.min():.3f}, {z.max():.3f}]")
                print(f"      After sigmoid range: [{a.min():.3f}, {a.max():.3f}]")
                if layer_idx == len(self.biases) - 1:  # Output layer
                    print(f"\n    🎯 Output activations (confidence per digit):")
                    for digit in range(10):
                        print(f"      Digit {digit}: {a[digit][0]:.4f}")
                    print(f"    Predicted digit: {np.argmax(a)}")
        
        # After the loop, 'a' contains the final output
        return a


    def SGD(self, training_data, epochs, mini_batch_size, eta,
            test_data=None):
        """
        Train the neural network using Stochastic Gradient Descent (SGD).
        
        SGD is the learning algorithm. It adjusts weights and biases to 
        minimize the error between predicted and actual outputs.
        
        Args:
            training_data: List of tuples (x, y) where:
                           x = input image (784, 1)
                           y = desired output (10, 1) - one-hot encoded digit
            epochs: Number of complete passes through training data
            mini_batch_size: How many training examples to process together
            eta: Learning rate (η) - controls how big each update is
            test_data: Optional test set to measure accuracy after each epoch
        
        The algorithm:
        1. Repeat 'epochs' times:
           2. Shuffle training data (randomness helps learning)
           3. Split into mini-batches
           4. For each mini-batch:
              5. Compute gradient (direction to adjust weights)
              6. Update weights and biases
           7. Optionally test accuracy
        """
        # If test data provided, get its length for progress reporting
        if test_data: 
            n_test = len(test_data)
        
        # Get total number of training examples
        n = len(training_data)
        
        if self.verbose:
            print("\n" + "="*70)
            print("STARTING TRAINING (Stochastic Gradient Descent)")
            print("="*70)
            print(f"Training samples: {n:,}")
            print(f"Epochs: {epochs}")
            print(f"Mini-batch size: {mini_batch_size}")
            print(f"Learning rate (η): {eta}")
            print(f"Mini-batches per epoch: {n // mini_batch_size}")
            if test_data:
                print(f"Test samples: {n_test:,}")
            print("="*70)
        
        # MAIN TRAINING LOOP: Repeat for specified number of epochs
        for j in range(epochs):
            
            if self.verbose:
                print(f"\n--- EPOCH {j} ---")
                print("Shuffling training data...")
            
            # STEP 1: Shuffle training data randomly
            # Why? Prevents the network from learning the order of examples
            # Makes learning more robust
            random.shuffle(training_data)
            
            # STEP 2: Create mini-batches
            # Split training data into chunks of size 'mini_batch_size'
            # Example: 50,000 images with batch size 10 → 5,000 mini-batches
            # range(0, n, mini_batch_size) gives: 0, 10, 20, 30, ..., 49990
            mini_batches = [
                training_data[k:k+mini_batch_size]  # Slice from k to k+10
                for k in range(0, n, mini_batch_size)
            ]
            
            if self.verbose:
                print(f"Created {len(mini_batches)} mini-batches")
                print("Training on mini-batches...", end="")
            
            # Track weight statistics before training
            if self.verbose:
                initial_weight_mean = np.mean([np.abs(w).mean() for w in self.weights])
            
            # STEP 3: Process each mini-batch
            # This is where the actual learning happens!
            for batch_idx, mini_batch in enumerate(mini_batches):
                # Show detailed calculation for first mini-batch
                show_calc = self.verbose and batch_idx == 0
                
                # Update weights and biases based on this mini-batch
                # eta is the learning rate - how much to adjust
                self.update_mini_batch(mini_batch, eta, show_calculations=show_calc)
                
                # Print progress every 1000 mini-batches
                if self.verbose and (batch_idx + 1) % 1000 == 0:
                    print(f" {batch_idx + 1}/{len(mini_batches)}...", end="")
            
            if self.verbose:
                print(" Done!")
                # Show weight change after epoch
                final_weight_mean = np.mean([np.abs(w).mean() for w in self.weights])
                print(f"    Average weight magnitude: {initial_weight_mean:.6f} → {final_weight_mean:.6f}")
                print(f"    Weight change: {(final_weight_mean - initial_weight_mean):.6f}")
            
            # STEP 4: Report progress (if test data provided)
            if test_data:
                if self.verbose:
                    print("Evaluating on test data...")
                # Evaluate: count how many test images we classify correctly
                num_correct = self.evaluate(test_data)
                accuracy = 100.0 * num_correct / n_test
                # Print: "Epoch 0: 9063 / 10000"
                print("Epoch {0}: {1} / {2} ({3:.2f}%)".format(
                    j, num_correct, n_test, accuracy))
            else:
                # Just print that this epoch is done
                print("Epoch {0} complete".format(j))


    def update_mini_batch(self, mini_batch, eta, show_calculations=False):
        """
        Update weights and biases using one mini-batch of training data.
        
        This implements one step of gradient descent:
        1. Compute gradient (how to adjust weights) for each example
        2. Average all the gradients
        3. Update weights and biases
        
        Args:
            mini_batch: List of tuples (x, y) - subset of training data
            eta: Learning rate
            show_calculations: If True, show detailed calculation info
        
        The gradient tells us: "adjust weights in THIS direction to 
        reduce the error"
        """
        # Create zero matrices with same shape as biases and weights
        # These will accumulate the gradients from all examples in mini-batch
        # nabla is the symbol ∇ (nabla) used for gradients in calculus
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        
        if show_calculations:
            print("\n" + "="*70)
            print("  🔬 MINI-BATCH UPDATE CALCULATIONS")
            print("="*70)
            print(f"  Processing {len(mini_batch)} training examples...\n")
        
        # STEP 1: Compute gradient for each training example
        for idx, (x, y) in enumerate(mini_batch):
            # x = input image (784, 1)
            # y = desired output (10, 1)
            
            if show_calculations and idx == 0:
                print(f"  Example {idx + 1}:")
                target_digit = np.argmax(y)
                print(f"    Target digit: {target_digit}")
                # Show feedforward with details
                output = self.feedforward(x, show_details=True)
                predicted = np.argmax(output)
                error = output - y
                cost = 0.5 * np.sum(error**2)
                print(f"\n    💰 Cost = 0.5 * ||output - target||² = {cost:.6f}")
                print(f"    Error magnitude: {np.linalg.norm(error):.6f}")
            
            # Backpropagation: computes gradient of cost function
            # Returns how much to adjust each weight and bias
            # "If we change weight[i][j] by delta_nabla_w[i][j], 
            #  we'll reduce the error"
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            
            if show_calculations and idx == 0:
                print(f"\n    📉 GRADIENTS (from backpropagation):")
                for layer_idx in range(len(delta_nabla_w)):
                    grad_w_mag = np.linalg.norm(delta_nabla_w[layer_idx])
                    grad_b_mag = np.linalg.norm(delta_nabla_b[layer_idx])
                    print(f"      Layer {layer_idx}: ||∇w|| = {grad_w_mag:.6f}, ||∇b|| = {grad_b_mag:.6f}")
            
            # STEP 2: Accumulate (sum up) all the gradients
            # We'll average them later
            nabla_b = [nb+dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw+dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        
        if show_calculations:
            print(f"\n  📊 AVERAGED GRADIENTS (over {len(mini_batch)} examples):")
            for layer_idx in range(len(nabla_w)):
                avg_grad_w = nabla_w[layer_idx] / len(mini_batch)
                avg_grad_b = nabla_b[layer_idx] / len(mini_batch)
                print(f"    Layer {layer_idx}: ||avg ∇w|| = {np.linalg.norm(avg_grad_w):.6f}, ||avg ∇b|| = {np.linalg.norm(avg_grad_b):.6f}")
            
            print(f"\n  ⚙️  WEIGHT UPDATE:")
            print(f"    Formula: w_new = w_old - (η / batch_size) * ∇w")
            print(f"    Learning rate η = {eta}")
            print(f"    Batch size = {len(mini_batch)}")
            print(f"    Update step size = η / batch_size = {eta / len(mini_batch)}")
        
        # STEP 3: Update weights using gradient descent formula:
        # new_weight = old_weight - (learning_rate / batch_size) * gradient
        # 
        # Why divide by len(mini_batch)? We're averaging the gradients
        # Why subtract? We want to go DOWN the cost gradient (minimize error)
        old_weights = [w.copy() for w in self.weights]
        self.weights = [w - (eta/len(mini_batch)) * nw
                        for w, nw in zip(self.weights, nabla_w)]
        
        # Update biases the same way
        self.biases = [b - (eta/len(mini_batch)) * nb
                       for b, nb in zip(self.biases, nabla_b)]
        
        if show_calculations:
            print(f"\n  📈 WEIGHT CHANGE MAGNITUDE:")
            for layer_idx in range(len(self.weights)):
                weight_change = self.weights[layer_idx] - old_weights[layer_idx]
                print(f"    Layer {layer_idx}: ||Δw|| = {np.linalg.norm(weight_change):.6f}")
            print("="*70)


    def backprop(self, x, y):
        """
        Compute the gradient of the cost function using backpropagation.
        
        Backpropagation is the algorithm that efficiently computes gradients.
        It works backward from output to input, computing how much each 
        weight contributed to the error.
        
        Args:
            x: Input training example (784, 1)
            y: Desired output (10, 1)
        
        Returns:
            (nabla_b, nabla_w): Gradients for biases and weights
            
        The algorithm:
        1. Forward pass: compute all activations
        2. Backward pass: compute error at output, propagate backward
        3. Use the errors to compute gradients
        """
        # Initialize gradient storage (same shape as biases/weights)
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        
        # === FORWARD PASS ===
        # Feed the input through the network and store all intermediate values
        # We need these for the backward pass
        
        activation = x  # First activation is just the input
        activations = [x]  # List to store activations of each layer
        zs = []  # List to store z vectors (before sigmoid) of each layer
        
        # Go through each layer
        for b, w in zip(self.biases, self.weights):
            # Compute z = w·a + b (weighted input)
            z = np.dot(w, activation) + b
            zs.append(z)  # Store z for later
            
            # Compute activation = σ(z)
            activation = sigmoid(z)
            activations.append(activation)  # Store activation for later
        
        # === BACKWARD PASS ===
        # Now work backward from output to input
        
        # STEP 1: Compute error at output layer
        # δ^L = (a^L - y) ⊙ σ'(z^L)
        # Where:
        # - a^L is actual output (activations[-1])
        # - y is desired output
        # - ⊙ is element-wise multiplication
        # - σ'(z^L) is derivative of sigmoid
        delta = self.cost_derivative(activations[-1], y) * \
            sigmoid_prime(zs[-1])
        
        # The error tells us how to adjust the last layer
        nabla_b[-1] = delta  # Gradient for biases
        nabla_w[-1] = np.dot(delta, activations[-2].transpose())  # Gradient for weights
        
        # STEP 2: Propagate the error backward through the network
        # The variable l iterates: 2, 3, 4, ..., num_layers-1
        # l=2 means second-to-last layer (because we use negative indexing)
        for l in range(2, self.num_layers):
            # Get z for this layer (going backward)
            z = zs[-l]
            
            # Compute derivative of sigmoid at z
            sp = sigmoid_prime(z)
            
            # Propagate error backward:
            # δ^l = (w^(l+1))^T · δ^(l+1) ⊙ σ'(z^l)
            # This says: error in layer l comes from error in layer l+1
            # weighted by how much layer l contributed to layer l+1
            delta = np.dot(self.weights[-l+1].transpose(), delta) * sp
            
            # Store gradients for this layer
            nabla_b[-l] = delta
            nabla_w[-l] = np.dot(delta, activations[-l-1].transpose())
        
        # Return the complete gradients
        return (nabla_b, nabla_w)


    def evaluate(self, test_data):
        """
        Evaluate the network's performance on test data.
        
        Args:
            test_data: List of tuples (x, y) where:
                       x = input image (784, 1)
                       y = correct digit (integer 0-9)
        
        Returns:
            Number of test images correctly classified
        
        How it works:
        1. For each test image, run feedforward to get output
        2. The output is 10 numbers - pick the highest (argmax)
        3. Compare to correct answer
        4. Count how many we got right
        """
        # For each test example:
        # - self.feedforward(x) gives output vector (10, 1)
        # - np.argmax() finds index of largest value (that's our prediction)
        # - y is the correct answer
        # Result: list of (prediction, actual) tuples
        test_results = [(np.argmax(self.feedforward(x)), y)
                        for (x, y) in test_data]
        
        # Count how many predictions match actual values
        # int(x == y) converts True→1, False→0
        # sum() adds them up
        return sum(int(x == y) for (x, y) in test_results)


    def cost_derivative(self, output_activations, y):
        r"""
        Compute the partial derivative of the cost function.
        
        For quadratic cost C = 0.5 * ||a - y||^2, where:
        - a is actual output
        - y is desired output
        
        The derivative ∂C/∂a = (a - y)
        
        This tells us: "how much does a small change in output affect the cost?"
        
        Args:
            output_activations: Actual output from network
            y: Desired output
            
        Returns:
            Gradient vector (how much to adjust output)
        """
        return (output_activations - y)


#### Miscellaneous functions
def sigmoid(z):
    """
    The sigmoid activation function: σ(z) = 1 / (1 + e^(-z))
    
    This function "squashes" any input to range (0, 1).
    
    Why sigmoid?
    - Smooth and differentiable (needed for backprop)
    - Non-linear (allows network to learn complex patterns)
    - Output can be interpreted as probability
    
    Examples:
    - σ(-∞) = 0
    - σ(0) = 0.5
    - σ(+∞) = 1
    
    When z is a vector, numpy applies sigmoid to each element.
    """
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    """
    Derivative of the sigmoid function.
    
    Mathematical property: σ'(z) = σ(z) * (1 - σ(z))
    
    This is needed for backpropagation to compute how fast 
    the sigmoid changes at point z.
    
    Why do we need the derivative?
    Backprop uses the chain rule, which requires derivatives
    of all activation functions.
    """
    return sigmoid(z) * (1 - sigmoid(z))


# ============================================================================
# EXAMPLE USAGE
# ============================================================================
if __name__ == "__main__":
    """
    Example of how to use this neural network:
    """
    print("Example 1: Create a simple network")
    print("=" * 50)
    net = Network([2, 3, 1])
    print(f"Created network with {net.num_layers} layers")
    print(f"Layer sizes: {net.sizes}")
    print()
    
    print("Example 2: For MNIST digit recognition:")
    print("=" * 50)
    print("import mnist_loader")
    print("training_data, validation_data, test_data = mnist_loader.load_data_wrapper()")
    print()
    print("# Create network: 784 inputs, 30 hidden, 10 outputs")
    print("net = Network([784, 30, 10])")
    print()
    print("# Train for 30 epochs, batch size 10, learning rate 3.0")
    print("net.SGD(training_data, 30, 10, 3.0, test_data=test_data)")
    print()
    print("Expected output:")
    print("Epoch 0: 9129 / 10000")
    print("Epoch 1: 9295 / 10000")
    print("...")
    print("Epoch 29: 9534 / 10000")
    print()
    print("Result: ~95% accuracy!")
