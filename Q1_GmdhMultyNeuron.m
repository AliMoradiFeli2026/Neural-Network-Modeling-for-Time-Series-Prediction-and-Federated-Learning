clear
clc
close

data = readmatrix('Time-series/ECG Datasets.xlsx');
num_data = size(data,1);
n = size(data,1);
m = size(data,2);

n0 = m-1;
n1 = 3;
eta = 0.005;
eta_bias = 0.0001;
epoch = 100;
a = -1;
b = +1;
percent_train = 0.7;
num_train = round(num_data*percent_train);
num_test = num_data-num_train;

%%% Normilize data
for ii=1:4
    data(:,ii) = data(:,ii)/max(abs(data(:,ii)));
end

%%% First GMDH layer
for g = 1:n1
    eval(sprintf('w1_%g = unifrnd(a,b,[5 1])', g));
    eval(sprintf('w1_%gb = unifrnd(a,b,[1 1])', g));
    eval(sprintf('o1_%g = zeros(n1, 1)', g));
    eval(sprintf('net1_%g = zeros(n1, 1)', g));
end
Weights = zeros(n1, 6);
Networks = zeros(n1, 1);
Outputs = zeros(n1, 2);
output_train = zeros(num_train, 1);
output_test = zeros(num_test, 1);
mse_train = zeros(n1, epoch);
mse_test = zeros(n1, epoch);
indice = zeros(n1, 2); 

for g = 1:n1
    error_train = zeros(num_train, 1);
    error_test = zeros(num_test, 1);

    for i = 1:epoch
        indice(g, :) = randperm(n1, 2);
        for j = 1:num_train
            input = data(j, 1:m-1);
            target = data(j, m);
            Networks(g, 1) = Weights(g, 1)*input(indice(g, 1)) + Weights(g, 2)*(input(indice(g, 1)))^2 + Weights(g, 3)*input(indice(g, 1))*input(indice(g, 2)) + Weights(g, 4)*(input(indice(g, 2)))^2 + Weights(g, 5)*input(indice(g, 2)) + Weights(g, 6);
            Outputs(g, 1) = Networks(g, 1);
            A = 1;
            output_train(j, g) = Outputs(g, 1);
            error_train(j) = target - Outputs(g, 1);

            Weights(g, 1) = Weights(g, 1) - eta*error_train(j)*(-1)*A'*input(1);
            Weights(g, 2) = Weights(g, 2) - eta*error_train(j)*(-1)*A'*(input(1)^2);
            Weights(g, 3) = Weights(g, 3) - eta*error_train(j)*(-1)*A'*(input(1)*input(2));
            Weights(g, 4) = Weights(g, 4) - eta*error_train(j)*(-1)*A'*(input(2)^2);
            Weights(g, 5) = Weights(g, 5) - eta*error_train(j)*(-1)*A'*input(2);
            Weights(g, 6) = Weights(g, 6) - eta*error_train(j)*(-1)*A'*1;
        end

        for j = 1:num_train
            input = data(j, 1:m-1);
            target = data(j, m);
            Networks(g, 1) = Weights(g, 1)*input(indice(g, 1)) + Weights(g, 2)*(input(indice(g, 1)))^2 + Weights(g, 3)*input(indice(g, 1))*input(indice(g, 2)) + Weights(g, 4)*(input(indice(g, 2)))^2 + Weights(g, 5)*input(indice(g, 2)) + Weights(g, 6);
            Outputs(g, 1) = Networks(g, 1);  
            output_train(j) = Outputs(g, 1);
            error_train(j) = target - Outputs(g, 1);
        end     
        mse_train(g, i) = mse(error_train);
        
        for j = 1+num_train:num_test+num_train
            input = data(j, 1:m-1);
            target = data(j, m);
            Networks(g, 1) = Weights(g, 1)*input(indice(g, 1)) + Weights(g, 2)*(input(indice(g, 1)))^2 + Weights(g, 3)*input(indice(g, 1))*input(indice(g, 2)) + Weights(g, 4)*(input(indice(g, 2)))^2 + Weights(g, 5)*input(indice(g, 2)) + Weights(g, 6);
            Outputs(g, 2) = Networks(g, 1);
            output_test(j - num_train) = Outputs(g, 2);
            error_test(j - num_train) = target - Outputs(g, 2);
        end
        mse_test(g, i) = mse(error_test);
        
%         figure(1);
%         subplot(2, 2, 1),plot(data(1:num_train, 4));
%         hold on;
%         plot(output_train, 'r', 'linewidth', 1);
%         hold off;
%         xlabel('Train Data');
%         ylabel('Output');
%         subplot(2, 2, 2),semilogy(mse_train(g, :));
%         hold off;
%         xlabel('Epoch');
%         ylabel('mse train');
%         subplot(2, 2, 3),plot(data(num_train+1:end, 4));
%         hold on;
%         plot(output_test, 'r', 'linewidth', 1);
%         hold off;
%         xlabel('Test Data');
%         ylabel('Output');   
%         subplot(2, 2, 4),semilogy(mse_test(g, :));
%         hold off;
%         xlabel('Epoch');
%         ylabel('mse test');
    end
%     figure(2);
%     plotregression(data(1:num_train, 4), output_train);
%     title('Regression Train');
%     
%     figure(3);
%     plotregression(data(num_train+1:end, 4), output_test);
%     title('Regression Test');
end
mse_train(:, end)
mse_test(:, end)
