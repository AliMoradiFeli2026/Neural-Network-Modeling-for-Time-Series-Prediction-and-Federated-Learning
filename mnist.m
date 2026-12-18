clc
clear
close all

% Load the MNIST dataset
% Please make sure that the MNIST data is in the current directory or add a path to it
data = load('train.csv');
labels = load('train.csv');
data = double(data.train_images);
labels = double(labels.train_labels);

% Preprocess the data
data = reshape(data, size(data, 1), []).';
data = data / 255; % Normalize the data
labels = categorical(labels); % Convert labels to categorical

% Federated learning settings
clients = 3;
client_data = cell(1, clients);
client_labels = cell(1, clients);

% Divide data evenly across clients
num_samples_per_client = floor(size(data, 2) / clients);
for client = 1:clients
    start_index = (client - 1) * num_samples_per_client + 1;
    end_index = client * num_samples_per_client;
    client_data{client} = data(:, start_index:end_index);
    client_labels{client} = labels(start_index:end_index);
end

% Neural network settings
input_size = size(data, 1); % Number of pixels
hidden_layer_size = 100; % Size of hidden layer
num_labels = 10; % 10 classes for MNIST digits
eta_nn = 0.01; % Learning rate
epoch = 10;

% Initialize weights
weights = cell(1, clients);
for client = 1:clients
    % We'll use He et al. initialization for ReLU units
    weights{client}.w1 = sqrt(2/input_size) * randn(hidden_layer_size, input_size);
    weights{client}.w2 = sqrt(2/hidden_layer_size) * randn(num_labels, hidden_layer_size);
end

% Training the neural networks
for e = 1:epoch
    for client = 1:clients
        w1 = weights{client}.w1;
        w2 = weights{client}.w2;
        for i = 1:size(client_data{client}, 2)
            % Forward propagation
            X = client_data{client}(:, i);
            z2 = w1 * X;
            a2 = max(0, z2); % ReLU activation
            z3 = w2 * a2;
            a3 = exp(z3); % softmax layer
            h = a3 / sum(a3);

            % Compute the error
            Y = full(ind2vec(double(client_labels{client}(i)) - 1));
            error = h - Y;

            % Backpropagation
            delta3 = error;
            delta2 = (w2' * delta3) .* (z2 > 0); % ReLU gradient

            % Weight updates
            w2 = w2 - eta_nn * delta3 * a2';
            w1 = w1 - eta_nn * delta2 * X';

            weights{client}.w1 = w1;
            weights{client}.w2 = w2;
        end
    end

    % Federated averaging
    total_w1 = zeros(size(weights{1}.w1));
    total_w2 = zeros(size(weights{1}.w2));
    for client = 1:clients
        total_w1 = total_w1 + weights{client}.w1;
        total_w2 = total_w2 + weights{client}.w2;
    end
    average_w1 = total_w1 / clients;
    average_w2 = total_w2 / clients;

    % Updating all clients with the new weights
    for client = 1:clients
        weights{client}.w1 = average_w1;
        weights{client}.w2 = average_w2;
    end
end

% Validation or testing step should be added here to assess the model