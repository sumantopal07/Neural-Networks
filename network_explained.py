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

    def __init__(self, sizes):
        """
        Initialize the neural network.
        
        Args:
            sizes: List of integers. Each integer is the number of neurons 
                   in that layer.
                   Example: [784, 30, 10] means:
                   - Layer 0 (input): 784 neurons (28×28 pixels)
                   - Layer 1 (hidden): 30 neurons
                   - Layer 2 (output): 10 neurons (digits 0-9)
        
        What happens:
        1. Store the network architecture
        2. Randomly initialize weights and biases
        """
        # Store how many layers we have
        # Example: [784, 30, 10] → num_layers = 3
        self.num_layers = len(sizes)
        
        # Store the layer sizes
        self.sizes = sizes
        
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


    def feedforward(self, a):
        """
        Compute the network's output for a given input.
        
        This is how the network "thinks" - it processes the input through
        all layers to produce an output.
        
        Args:
            a: Input vector (column vector shape (n, 1))
               For MNIST: (784, 1) representing pixel values
        
        Returns:
            Output vector (column vector)
            For MNIST: (10, 1) with confidence for each digit
        
        The math: a' = σ(w·a + b)
        - w·a: Matrix multiply weights times activations
        - +b: Add bias
        - σ(): Apply sigmoid function (squashes to 0-1 range)
        """
        # Loop through each layer's biases and weights together
        # zip(self.biases, self.weights) pairs them up:
        #   → [(biases_layer1, weights_layer1), (biases_layer2, weights_layer2)]
        for b, w in zip(self.biases, self.weights):
            # Step 1: Multiply weights by current activations
            # np.dot(w, a) performs matrix multiplication
            
            # Step 2: Add bias vector
            # +b adds the bias to each neuron
            
            # Step 3: Apply sigmoid activation function
            # sigmoid() converts each value to 0-1 range
            # This becomes the activation (output) of this layer
            a = sigmoid(np.dot(w, a) + b)
            
            # Now 'a' is the output of this layer
            # It becomes the input to the next layer
            # Loop continues until we've gone through all layers
        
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
        
        # MAIN TRAINING LOOP: Repeat for specified number of epochs
        for j in range(epochs):
            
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
            
            # STEP 3: Process each mini-batch
            # This is where the actual learning happens!
            for mini_batch in mini_batches:
                # Update weights and biases based on this mini-batch
                # eta is the learning rate - how much to adjust
                self.update_mini_batch(mini_batch, eta)
            
            # STEP 4: Report progress (if test data provided)
            if test_data:
                # Evaluate: count how many test images we classify correctly
                num_correct = self.evaluate(test_data)
                # Print: "Epoch 0: 9063 / 10000"
                print("Epoch {0}: {1} / {2}".format(j, num_correct, n_test))
            else:
                # Just print that this epoch is done
                print("Epoch {0} complete".format(j))


    def update_mini_batch(self, mini_batch, eta):
        """
        Update weights and biases using one mini-batch of training data.
        
        This implements one step of gradient descent:
        1. Compute gradient (how to adjust weights) for each example
        2. Average all the gradients
        3. Update weights and biases
        
        Args:
            mini_batch: List of tuples (x, y) - subset of training data
            eta: Learning rate
        
        The gradient tells us: "adjust weights in THIS direction to 
        reduce the error"
        """
        # Create zero matrices with same shape as biases and weights
        # These will accumulate the gradients from all examples in mini-batch
        # nabla is the symbol ∇ (nabla) used for gradients in calculus
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        
        # STEP 1: Compute gradient for each training example
        for x, y in mini_batch:
            # x = input image (784, 1)
            # y = desired output (10, 1)
            
            # Backpropagation: computes gradient of cost function
            # Returns how much to adjust each weight and bias
            # "If we change weight[i][j] by delta_nabla_w[i][j], 
            #  we'll reduce the error"
            delta_nabla_b, delta_nabla_w = self.backprop(x, y)
            
            # STEP 2: Accumulate (sum up) all the gradients
            # We'll average them later
            nabla_b = [nb+dnb for nb, dnb in zip(nabla_b, delta_nabla_b)]
            nabla_w = [nw+dnw for nw, dnw in zip(nabla_w, delta_nabla_w)]
        
        # STEP 3: Update weights using gradient descent formula:
        # new_weight = old_weight - (learning_rate / batch_size) * gradient
        # 
        # Why divide by len(mini_batch)? We're averaging the gradients
        # Why subtract? We want to go DOWN the cost gradient (minimize error)
        self.weights = [w - (eta/len(mini_batch)) * nw
                        for w, nw in zip(self.weights, nabla_w)]
        
        # Update biases the same way
        self.biases = [b - (eta/len(mini_batch)) * nb
                       for b, nb in zip(self.biases, nabla_b)]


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
