clear
clc
close

data = readmatrix('Time-series/ECG Datasets.xlsx');
num_data = size(data,1);
n = size(data,1);
m = size(data,2);

n0 = m-1;
n1 = 3;
eta_GMDH = 0.005;
eta_bias_GMDH = 0.0001;
epoch_GMDH = 100;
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
data_train = zeros(g, num_train);
data_test = zeros(g, num_test);
mse_train = zeros(n1, epoch_GMDH);
mse_test = zeros(n1, epoch_GMDH);
indice = zeros(n1, 2); 

for g = 1:n1
    error_train = zeros(num_train, 1);
    error_test = zeros(num_test, 1);

    for i = 1:epoch_GMDH
        indice(g, :) = randperm(n1, 2);
        for j = 1:num_train
            input = data(j, 1:m-1);
            target = data(j, m);
            Networks(g, 1) = Weights(g, 1)*input(indice(g, 1)) + Weights(g, 2)*(input(indice(g, 1)))^2 + Weights(g, 3)*input(indice(g, 1))*input(indice(g, 2)) + Weights(g, 4)*(input(indice(g, 2)))^2 + Weights(g, 5)*input(indice(g, 2)) + Weights(g, 6);
            Outputs(g, 1) = Networks(g, 1);
            A = 1;
            output_train(j, g) = Outputs(g, 1);
            error_train(j) = target - Outputs(g, 1);

            Weights(g, 1) = Weights(g, 1) - eta_GMDH*error_train(j)*(-1)*A'*input(1);
            Weights(g, 2) = Weights(g, 2) - eta_GMDH*error_train(j)*(-1)*A'*(input(1)^2);
            Weights(g, 3) = Weights(g, 3) - eta_GMDH*error_train(j)*(-1)*A'*(input(1)*input(2));
            Weights(g, 4) = Weights(g, 4) - eta_GMDH*error_train(j)*(-1)*A'*(input(2)^2);
            Weights(g, 5) = Weights(g, 5) - eta_GMDH*error_train(j)*(-1)*A'*input(2);
            Weights(g, 6) = Weights(g, 6) - eta_GMDH*error_train(j)*(-1)*A'*1;
        end

        for j = 1:num_train
            input = data(j, 1:m-1);
            target = data(j, m);
            Networks(g, 1) = Weights(g, 1)*input(indice(g, 1)) + Weights(g, 2)*(input(indice(g, 1)))^2 + Weights(g, 3)*input(indice(g, 1))*input(indice(g, 2)) + Weights(g, 4)*(input(indice(g, 2)))^2 + Weights(g, 5)*input(indice(g, 2)) + Weights(g, 6);
            Outputs(g, 1) = Networks(g, 1);  
            output_train(j) = Outputs(g, 1);
            error_train(j) = target - Outputs(g, 1);
            data_train(g, j) = output_train(j);
        end     
        mse_train(g, i) = mse(error_train);
        
        for j = 1+num_train:num_data
            input = data(j, 1:m-1);
            target = data(j, m);
            Networks(g, 1) = Weights(g, 1)*input(indice(g, 1)) + Weights(g, 2)*(input(indice(g, 1)))^2 + Weights(g, 3)*input(indice(g, 1))*input(indice(g, 2)) + Weights(g, 4)*(input(indice(g, 2)))^2 + Weights(g, 5)*input(indice(g, 2)) + Weights(g, 6);
            Outputs(g, 2) = Networks(g, 1);
            output_test(j - num_train) = Outputs(g, 2);
            error_test(j - num_train) = target - Outputs(g, 2);
            data_test(g, j - num_train) = output_test(j - num_train);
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


%--------------------------------------------------------------------------
n2 = n1; 


n3 = 10;
n4 = 1;
eta_MLP = 0.001;
eta_bias_MLP = 0.001;
epoch_MLP = 200;
alpha = 0.5;
beta = 0.5;

%%% RBF layer
w3 = unifrnd(a,b,[n3 n2]);
w3b = unifrnd(a,b,[1 1]);
net3 = zeros(n3, 1);
o3 = zeros(n3, 1);

w4U = unifrnd(a,b,[n4 n3]);
w4L = unifrnd(a,b,[n4 n3]);
net4U = zeros(n4, 1);
net4L = zeros(n4, 1);
o4U = zeros(n4, 1);
o4L = zeros(n4, 1);
o4 = zeros(n4, 1);

train_data = data_train';
test_data = data_test';
for ii=1:n2
    train_data(:,ii) = train_data(:,ii)/max(abs(train_data(:,ii)));
end
for ii=1:n2
    test_data(:,ii) = test_data(:,ii)/max(abs(test_data(:,ii)));
end

error_train = zeros(num_train,1);
error_test = zeros(num_test,1);
output_train = zeros(num_train,1);
output_test = zeros(num_test,1);
mse_train = zeros(epoch_MLP,1);
mse_test = zeros(epoch_MLP,1);
for i = 1:epoch_MLP
    for j = 1:num_train        
        input = train_data(j, :);
        target = data(j, m);
        net3 = w3*input' + w3b;
        net4U = w4U*o3;
        net4L = w4L*o3;
        o3 = logsig(net3);
        o4U = max(net4U, net4L);
        o4L = min(net4U, net4L);
        o4 = alpha*o4U + beta*o4L;
        error_train(j) = target - o4;
        
        f3 = o3.*(1 - o3);
        f4U = 1;
        f4L = 1;
        
        if net4U >= net4L
            w3 = w3 - eta_MLP*error_train(j)*(-1)*(alpha*(f4U)*w4U*(f3)*input + beta*(f4L)*w4L*(f3)*input);
            w3b = w3b - eta_MLP*error_train(j)*(-1)*(alpha*(f4U)*w4U*(f3)*1 + beta*(f4L)*w4L*(f3)*1);
            w4U = w4U - eta_MLP*error_train(j)*(-1)*alpha*(f4U)*o3';
            w4L = w4L - eta_MLP*error_train(j)*(-1)*beta*(f4L)*o3';
        elseif net4L >= net4U
            w3 = w3 - eta_MLP*error_train(j)*(-1)*(beta*(f4U)*w4U*(f3)*input + alpha*(f4L)*w4L*(f3)*input);
            w3b = w3b - eta_MLP*error_train(j)*(-1)*(beta*(f4U)*w4U*(f3)*1 + alpha*(f4L)*w4L*(f3)*1);
            w4U = w4U - eta_MLP*error_train(j)*(-1)*beta*(f4L)*o3';
            w4L = w4L - eta_MLP*error_train(j)*(-1)*alpha*(f4U)*o3';
        end
        alpha = alpha - eta_MLP*error_train(j)*(-1)*o4U;
        beta = beta - eta_MLP*error_train(j)*(-1)*o4L;
    end
    
    for j = 1:num_train
        input = train_data(j, :);
        target = data(j, m);
        net3 = w3*input' + w3b;
        net4U = w4U*o3;
        net4L = w4L*o3;
        o3 = logsig(net3);
        o4U = max(net4U, net4L);
        o4L = min(net4U, net4L);
        o4 = alpha*o4U + beta*o4L;
        output_train(j) = o4;
        error_train(j) = target - o4;
    end
    mse_train(i) = mse(error_train);
    
    for j = 1 + num_train:num_data
        input = test_data(j - num_train, :);
        target = data(j, m);
        net3 = w3*input' + w3b;
        net4U = w4U*o3;
        net4L = w4L*o3;
        o3 = logsig(net3);
        o4U = max(net4U, net4L);
        o4L = min(net4U, net4L);
        o4 = alpha*o4U + beta*o4L;
        output_test(j - num_train) = o4;
        error_test(j - num_train) = target - o4;
    end
    mse_test(i) = mse(error_test);
     
    figure(1);
    subplot(2, 2, 1),plot(train_data);
    hold on;
    plot(output_train, 'r', 'linewidth', 1);
    hold off;
    xlabel('Train Data');
    ylabel('Output');

    subplot(2, 2, 2),semilogy(mse_train(1:i));
    hold off;
    xlabel('Epoch');
    ylabel('mse train');
    
    subplot(2, 2, 3),plot(test_data);
    hold on;
    plot(output_test, 'r', 'linewidth', 1);
    hold off;
    xlabel('Test Data');
    ylabel('Output');
    
    subplot(2, 2, 4),semilogy(mse_test(1:i));
    hold off;
    xlabel('Epoch');
    ylabel('mse test');
 
end

figure(2);
plotregression(data(1:num_train, 4),output_train);
title('Regression Train');

figure(3);
plotregression(data(num_train+1:num_data, 4),output_test);
title('Regression Test');

mse_train_result = mse_train(epoch_MLP)
mse_test_result = mse_test(epoch_MLP)