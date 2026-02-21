# backend.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend-backend communication

class Neuron:
    """
    Single Neuron implementation from scratch
    This class represents a single artificial neuron with:
    - weights: connection strengths
    - bias: threshold value
    - activation function: step function for binary output
    """
    
    def __init__(self, num_inputs):
        """
        Initialize a neuron with random weights and bias
        Args:
            num_inputs: number of input features
        """
        # Initialize weights randomly between -1 and 1
        # Shape: (num_inputs,) - a 1D array
        self.weights = np.random.uniform(-1, 1, num_inputs)
        
        # Initialize bias randomly between -1 and 1
        self.bias = np.random.uniform(-1, 1)
        
    def activation(self, x):
        """
        Step activation function
        Returns 1 if input >= 0, else 0
        This is a binary classifier
        """
        return 1 if x >= 0 else 0
    
    def forward(self, inputs):
        """
        Forward pass: compute the neuron's output
        Formula: output = activation(∑(weight_i * input_i) + bias)
        
        Args:
            inputs: input values (list or numpy array)
        Returns:
            neuron output (0 or 1)
        """
        # Convert inputs to numpy array for efficient computation
        inputs = np.array(inputs)
        
        # Calculate weighted sum: dot product of weights and inputs
        # This is equivalent to: sum(w_i * x_i) for all i
        weighted_sum = np.dot(self.weights, inputs)
        
        # Add bias
        total = weighted_sum + self.bias
        
        # Apply activation function
        output = self.activation(total)
        
        return output
    
    def train(self, inputs, target, learning_rate=0.1):
        """
        Train the neuron using Perceptron Learning Rule
        Formula: new_weight = old_weight + learning_rate * (target - output) * input
        Formula: new_bias = old_bias + learning_rate * (target - output)
        
        Args:
            inputs: input values
            target: expected output (0 or 1)
            learning_rate: step size for weight updates
        Returns:
            error: difference between target and actual output
        """
        # Get current output
        output = self.forward(inputs)
        
        # Calculate error (target - output)
        error = target - output
        
        # Update weights and bias only if there's an error
        if error != 0:
            inputs = np.array(inputs)
            
            # Update each weight: w_new = w_old + learning_rate * error * input
            self.weights += learning_rate * error * inputs
            
            # Update bias: b_new = b_old + learning_rate * error
            self.bias += learning_rate * error
        
        return error


class Layer:
    """
    A layer containing multiple neurons
    This class manages a collection of neurons that work in parallel
    """
    
    def __init__(self, num_neurons, num_inputs_per_neuron):
        """
        Initialize a layer with multiple neurons
        Args:
            num_neurons: number of neurons in this layer
            num_inputs_per_neuron: number of inputs each neuron receives
        """
        self.neurons = []
        
        # Create the specified number of neurons
        for i in range(num_neurons):
            neuron = Neuron(num_inputs_per_neuron)
            self.neurons.append(neuron)
    
    def forward(self, inputs):
        """
        Forward pass through all neurons in the layer
        Each neuron processes the same inputs independently
        
        Args:
            inputs: input values for all neurons
        Returns:
            list of outputs from each neuron
        """
        outputs = []
        for neuron in self.neurons:
            output = neuron.forward(inputs)
            outputs.append(output)
        return outputs
    
    def train(self, inputs, targets, learning_rate=0.1):
        """
        Train all neurons in the layer
        Each neuron learns independently based on its own target
        
        Args:
            inputs: input values
            targets: list of target values for each neuron
            learning_rate: learning rate for weight updates
        Returns:
            list of errors for each neuron
        """
        errors = []
        for i, neuron in enumerate(self.neurons):
            error = neuron.train(inputs, targets[i], learning_rate)
            errors.append(error)
        return errors


# Global instances to store our models
single_neuron = None
layer = None

@app.route('/')
def home():
    """Home endpoint to verify the backend is running"""
    return jsonify({
        'message': 'Perceptron Backend is running!',
        'endpoints': {
            'create_single_neuron': '/create_single_neuron/<int:num_inputs>',
            'create_layer': '/create_layer/<int:num_neurons>/<int:inputs_per_neuron>',
            'single_neuron_forward': '/single_neuron_forward (POST)',
            'layer_forward': '/layer_forward (POST)',
            'train_single_neuron': '/train_single_neuron (POST)',
            'train_layer': '/train_layer (POST)'
        }
    })

@app.route('/create_single_neuron/<int:num_inputs>')
def create_single_neuron(num_inputs):
    """
    Create a single neuron
    Args:
        num_inputs: number of inputs the neuron should have
    """
    global single_neuron
    single_neuron = Neuron(num_inputs)
    return jsonify({
        'message': f'Single neuron created with {num_inputs} inputs',
        'initial_weights': single_neuron.weights.tolist(),
        'initial_bias': single_neuron.bias
    })

@app.route('/create_layer/<int:num_neurons>/<int:inputs_per_neuron>')
def create_layer(num_neurons, inputs_per_neuron):
    """
    Create a layer with multiple neurons
    Args:
        num_neurons: number of neurons in the layer
        inputs_per_neuron: number of inputs each neuron receives
    """
    global layer
    layer = Layer(num_neurons, inputs_per_neuron)
    
    # Get initial states of all neurons
    neurons_data = []
    for i, neuron in enumerate(layer.neurons):
        neurons_data.append({
            'neuron_id': i,
            'weights': neuron.weights.tolist(),
            'bias': neuron.bias
        })
    
    return jsonify({
        'message': f'Layer created with {num_neurons} neurons',
        'neurons': neurons_data
    })

@app.route('/single_neuron_forward', methods=['POST'])
def single_neuron_forward():
    """
    Perform forward pass through single neuron
    Expects JSON with 'inputs' field
    """
    global single_neuron
    if single_neuron is None:
        return jsonify({'error': 'Create a neuron first!'}), 400
    
    data = request.get_json()
    inputs = data.get('inputs')
    
    if not inputs:
        return jsonify({'error': 'No inputs provided!'}), 400
    
    output = single_neuron.forward(inputs)
    
    # Calculate weighted sum for explanation
    weighted_sum = np.dot(single_neuron.weights, np.array(inputs))
    total = weighted_sum + single_neuron.bias
    
    return jsonify({
        'inputs': inputs,
        'weights': single_neuron.weights.tolist(),
        'bias': single_neuron.bias,
        'weighted_sum': float(weighted_sum),
        'total_before_activation': float(total),
        'output': output
    })

@app.route('/layer_forward', methods=['POST'])
def layer_forward():
    """
    Perform forward pass through all neurons in the layer
    Expects JSON with 'inputs' field
    """
    global layer
    if layer is None:
        return jsonify({'error': 'Create a layer first!'}), 400
    
    data = request.get_json()
    inputs = data.get('inputs')
    
    if not inputs:
        return jsonify({'error': 'No inputs provided!'}), 400
    
    outputs = layer.forward(inputs)
    
    # Get detailed information for each neuron
    neurons_details = []
    for i, neuron in enumerate(layer.neurons):
        weighted_sum = np.dot(neuron.weights, np.array(inputs))
        total = weighted_sum + neuron.bias
        neurons_details.append({
            'neuron_id': i,
            'weights': neuron.weights.tolist(),
            'bias': neuron.bias,
            'weighted_sum': float(weighted_sum),
            'total_before_activation': float(total),
            'output': outputs[i]
        })
    
    return jsonify({
        'inputs': inputs,
        'layer_outputs': outputs,
        'neurons_details': neurons_details
    })

@app.route('/train_single_neuron', methods=['POST'])
def train_single_neuron():
    """
    Train the single neuron
    Expects JSON with 'inputs', 'target', and optional 'learning_rate'
    """
    global single_neuron
    if single_neuron is None:
        return jsonify({'error': 'Create a neuron first!'}), 400
    
    data = request.get_json()
    inputs = data.get('inputs')
    target = data.get('target')
    learning_rate = data.get('learning_rate', 0.1)
    
    if not inputs or target is None:
        return jsonify({'error': 'Provide both inputs and target!'}), 400
    
    # Store old weights and bias for comparison
    old_weights = single_neuron.weights.copy()
    old_bias = single_neuron.bias
    
    # Train the neuron
    error = single_neuron.train(inputs, target, learning_rate)
    
    # Calculate output after training
    output = single_neuron.forward(inputs)
    
    return jsonify({
        'before_training': {
            'weights': old_weights.tolist(),
            'bias': old_bias,
            'output': 1 if np.dot(old_weights, inputs) + old_bias >= 0 else 0
        },
        'after_training': {
            'weights': single_neuron.weights.tolist(),
            'bias': single_neuron.bias,
            'output': output
        },
        'error': error,
        'learning_rate': learning_rate,
        'inputs': inputs,
        'target': target
    })

@app.route('/train_layer', methods=['POST'])
def train_layer():
    """
    Train all neurons in the layer
    Expects JSON with 'inputs', 'targets', and optional 'learning_rate'
    """
    global layer
    if layer is None:
        return jsonify({'error': 'Create a layer first!'}), 400
    
    data = request.get_json()
    inputs = data.get('inputs')
    targets = data.get('targets')
    learning_rate = data.get('learning_rate', 0.1)
    
    if not inputs or not targets:
        return jsonify({'error': 'Provide both inputs and targets!'}), 400
    
    if len(targets) != len(layer.neurons):
        return jsonify({'error': f'Expected {len(layer.neurons)} targets!'}), 400
    
    # Store old states
    old_states = []
    for neuron in layer.neurons:
        old_states.append({
            'weights': neuron.weights.copy(),
            'bias': neuron.bias
        })
    
    # Train the layer
    errors = layer.train(inputs, targets, learning_rate)
    
    # Get new states
    new_states = []
    for neuron in layer.neurons:
        new_states.append({
            'weights': neuron.weights.tolist(),
            'bias': neuron.bias
        })
    
    return jsonify({
        'before_training': old_states,
        'after_training': new_states,
        'errors': errors,
        'learning_rate': learning_rate,
        'inputs': inputs,
        'targets': targets
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)