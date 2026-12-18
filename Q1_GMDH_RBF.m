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
n2 = 5;
n3 = 1;
eta_RBF = 0.0001;
eta_bias_RBF = 0.0001;
eta_sigma = 0.0001;
epoch_RBF = 200;
eta_center = 0.01;

%%% RBF layer
center = unifrnd(0, 1, [n2 n1]);
sigma = unifrnd(0, 1, [n2 1]);
net2 = zeros(n2, 1);
o2 = zeros(n2, 1);

w3 = unifrnd(a,b,[n3 n2]);
w3b = unifrnd(a,b,[1 1]);
net3 = zeros(n3, 1);
o3 = zeros(n3, 1);

train_data = data_train';
test_data = data_test';
for ii=1:n1
    train_data(:,ii) = train_data(:,ii)/max(abs(train_data(:,ii)));
end
for ii=1:n1
    test_data(:,ii) = test_data(:,ii)/max(abs(test_data(:,ii)));
end

error_train = zeros(num_train,1);
error_test = zeros(num_test,1);
output_train = zeros(num_train,1);
output_test = zeros(num_test,1);
mse_train = zeros(epoch_RBF,1);
mse_test = zeros(epoch_RBF,1);
input = zeros(n2, n1);
for i = 1:epoch_RBF
    for j = 1:num_train
        for k=1:n2        
            input(k, :) = train_data(j, :);
        end
        target = data(j, m);
        for t=1:n2
            net2(t) = norm(input(t)-center(t), 1);
        end
        net3 = w3*o2 + w3b;
        o2 = exp(-(net2.^2)./(2*sigma));
        o3 = net3;
        error_train(j) = target - o3;
        
        w3 = w3 - eta_RBF*error_train(j)*(-1)*(1)*o2';
        w3b = w3b - eta_bias_RBF*error_train(j)*(-1)*(1)*1;
        sigma = sigma - eta_sigma*error_train(j)*(-1)*(1)*w3'*(((net2.^2)./(sigma.^2))'*o2);
%         center = center - eta_center*error_train(j)*(-1)*(1)*w3*((-()/sigma)*o2);
    end
    
    for j = 1:num_train
        for k=1:n2        
            input(k, :) = train_data(j, :);
        end
        target = data(j, m);
        for t=1:n2
            net2(t) = norm(input(t)-center(t), 1);
        end
        net3 = w3*o2 + w3b;
        o2 = exp(-(net2.^2)./(2*sigma));
        o3 = net3;
        output_train(j) = o3;
        error_train(j) = target - o3;
    end
    mse_train(i) = mse(error_train);
    
    for j=1+num_train:num_data
        for k=1:n2        
            input(k, :) = test_data(j - num_train, :);
        end
        target = data(j, m);
        for t=1:n2
            net2(t) = norm(input(t)-center(t), 1);
        end
        net3 = w3*o2 + w3b;
        o2 = exp(-(net2.^2)./(2*sigma));
        o3 = net3;
        output_test(j - num_train) = o3;
        error_test(j - num_train) = target - o3;
    end
    mse_test(i)=mse(error_test);
     
    figure(1);
    subplot(2,2,1),plot(train_data);
    hold on;
    plot(output_train,'r','linewidth',1);
    hold off;
    xlabel('Train Data');
    ylabel('Output');

    subplot(2,2,2),semilogy(mse_train(1:i));
    hold off;
    xlabel('Epoch');
    ylabel('mse train');
    
    subplot(2,2,3),plot(test_data);
    hold on;
    plot(output_test,'r','linewidth',1);
    hold off;
    xlabel('Test Data');
    ylabel('Output');
    
    subplot(2,2,4),semilogy(mse_test(1:i));
    hold off;
    xlabel('Epoch');
    ylabel('mse test');
 
end

figure(2);
plotregression(data(1:num_train,4),output_train);
title('Regression Train');

figure(3);
plotregression(data(num_train+1:num_data,4),output_test);
title('Regression Test');

mse_train_result = mse_train(epoch)
mse_test_result = mse_test(epoch)