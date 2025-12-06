import java.util.Random;

public class NeuralNetwork {
    private double[][] weights1; // Input to hidden layer
    private double[][] weights2; // Hidden to output layer
    private double[] bias1;      // Hidden layer bias
    private double[] bias2;      // Output layer bias
    private double learningRate;
    
    public NeuralNetwork(int inputSize, int hiddenSize, int outputSize, double learningRate) {
        this.learningRate = learningRate;
        Random rand = new Random();
        
        // Initialize weights with random values
        weights1 = new double[inputSize][hiddenSize];
        weights2 = new double[hiddenSize][outputSize];
        bias1 = new double[hiddenSize];
        bias2 = new double[outputSize];
        
        // Random initialization
        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < hiddenSize; j++) {
                weights1[i][j] = rand.nextGaussian() * 0.5;
            }
        }
        
        for (int i = 0; i < hiddenSize; i++) {
            for (int j = 0; j < outputSize; j++) {
                weights2[i][j] = rand.nextGaussian() * 0.5;
            }
        }
    }
    
    // Sigmoid activation function
    private double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }
    
    // Derivative of sigmoid
    private double sigmoidDerivative(double x) {
        return x * (1.0 - x);
    }
    
    // Forward pass
    public double[] predict(double[] input) {
        // Hidden layer
        double[] hidden = new double[weights1[0].length];
        for (int j = 0; j < hidden.length; j++) {
            double sum = bias1[j];
            for (int i = 0; i < input.length; i++) {
                sum += input[i] * weights1[i][j];
            }
            hidden[j] = sigmoid(sum);
        }
        
        // Output layer
        double[] output = new double[weights2[0].length];
        for (int j = 0; j < output.length; j++) {
            double sum = bias2[j];
            for (int i = 0; i < hidden.length; i++) {
                sum += hidden[i] * weights2[i][j];
            }
            output[j] = sigmoid(sum);
        }
        
        return output;
    }
    
    // Training with backpropagation
    public void train(double[] input, double[] target) {
        // Forward pass
        double[] hidden = new double[weights1[0].length];
        for (int j = 0; j < hidden.length; j++) {
            double sum = bias1[j];
            for (int i = 0; i < input.length; i++) {
                sum += input[i] * weights1[i][j];
            }
            hidden[j] = sigmoid(sum);
        }
        
        double[] output = new double[weights2[0].length];
        for (int j = 0; j < output.length; j++) {
            double sum = bias2[j];
            for (int i = 0; i < hidden.length; i++) {
                sum += hidden[i] * weights2[i][j];
            }
            output[j] = sigmoid(sum);
        }
        
        // Backpropagation
        // Calculate output layer error
        double[] outputError = new double[output.length];
        for (int i = 0; i < output.length; i++) {
            outputError[i] = (target[i] - output[i]) * sigmoidDerivative(output[i]);
        }
        
        // Calculate hidden layer error
        double[] hiddenError = new double[hidden.length];
        for (int i = 0; i < hidden.length; i++) {
            double error = 0;
            for (int j = 0; j < output.length; j++) {
                error += outputError[j] * weights2[i][j];
            }
            hiddenError[i] = error * sigmoidDerivative(hidden[i]);
        }
        
        // Update weights and biases
        for (int i = 0; i < hidden.length; i++) {
            for (int j = 0; j < output.length; j++) {
                weights2[i][j] += learningRate * outputError[j] * hidden[i];
            }
        }
        
        for (int i = 0; i < input.length; i++) {
            for (int j = 0; j < hidden.length; j++) {
                weights1[i][j] += learningRate * hiddenError[j] * input[i];
            }
        }
        
        for (int i = 0; i < output.length; i++) {
            bias2[i] += learningRate * outputError[i];
        }
        
        for (int i = 0; i < hidden.length; i++) {
            bias1[i] += learningRate * hiddenError[i];
        }
    }
    
    // Main method with XOR example
    public static void main(String[] args) {
        // Create a neural network: 2 inputs, 4 hidden neurons, 1 output
        NeuralNetwork nn = new NeuralNetwork(2, 4, 1, 0.5);
        
        // XOR training data
        double[][] inputs = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };
        
        double[][] targets = {
            {0},
            {1},
            {1},
            {0}
        };
        
        // Training
        System.out.println("Training the neural network on XOR...\n");
        for (int epoch = 0; epoch < 10000; epoch++) {
            for (int i = 0; i < inputs.length; i++) {
                nn.train(inputs[i], targets[i]);
            }
            
            if (epoch % 2000 == 0) {
                System.out.println("Epoch " + epoch);
                for (int i = 0; i < inputs.length; i++) {
                    double[] output = nn.predict(inputs[i]);
                    System.out.printf("Input: [%.0f, %.0f] -> Output: %.4f (Target: %.0f)\n",
                        inputs[i][0], inputs[i][1], output[0], targets[i][0]);
                }
                System.out.println();
            }
        }
        
        // Final results
        System.out.println("Final Results:");
        for (int i = 0; i < inputs.length; i++) {
            double[] output = nn.predict(inputs[i]);
            System.out.printf("Input: [%.0f, %.0f] -> Output: %.4f (Target: %.0f)\n",
                inputs[i][0], inputs[i][1], output[0], targets[i][0]);
        }
    }
}
