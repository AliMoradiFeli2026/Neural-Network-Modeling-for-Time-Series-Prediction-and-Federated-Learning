clear
clc;
close

data = readmatrix('Time-series/ECG Datasets.xlsx');
num_data = size(data,1);

n = size(data,1);
m = size(data,2);

n0 = m-1;
n1 = m-1;

percent_train = 0.7;
num_train = round(num_data*percent_train);
num_test = num_data-num_train;

for ii=1:4
    data(:,ii) = data(:,ii)/max(abs(data(:,ii)));
end

eta = 0.005;
eta_bias = 0.0001;
epoch = 100;
a = -1;
b = +1;

%%% First GMDH layer
for g = 1:n1
    eval(sprintf('w1_%g = unifrnd(a,b,[5 1])', g));
    eval(sprintf('w1_%gb = unifrnd(a,b,[1 1])', g));
    eval(sprintf('o1_%g = zeros(n1, 1)', g));
    eval(sprintf('net1_%g = zeros(n1, 1)', g));
end

error_train = zeros(num_train, 1);
error_test = zeros(num_test, 1);

output_train = zeros(num_train, 1);
output_test = zeros(num_test, 1);

mse_train = zeros(1, epoch);
mse_test = zeros(1, epoch);

for i=1:epoch
    for j=1:num_train
        input = data(j, 1:m-1);
        target = data(j, m);
        net1_1 = w1_1(1)*input(1) + w1_1(2)*(input(1))^2 + w1_1(3)*input(2)*input(1) + w1_1(4)*(input(2))^2 + w1_1(5)*input(2) + w1_1b;
%         net1_2 = w1(6)*input(1) + w1(7)*(input(1))^2 + w1(8)*input(3)*input(1) + w1(9)*(input(3))^2 + w1(10)*input(3) + w1b;
%         net1_3 = w1(11)*input(3) + w1(12)*(input(3))^2 + w1(13)*input(2)*input(3) + w1(14)*(input(2))^2 + w1(15)*input(2) + w1b;
        o1_1 = net1_1;
        A = 1;
        %%%Relu
%         o1_1 = max(net1_1, 0);     
        %%%logsig
%         o1_1 = logsig(net1_1);
        %%%tansig
%         o1 = tansig(net1_1);
        %%%LeakyRelu
%         o1 = max(0.01*net1_1, net1_1);
        
        output_train(j) = o1_1;
        error_train(j) = target - o1_1;

        %%%Relu
%         if net1_1>0
%             A = diag(1);
%         else 
%             A = 0;
%         end
        %%%logsig
%         A = diag(o1_1.*(1 - o1_1));
        %%%tansig
%         A = diag(1 - o1.^2);
        %%%LeakyRelu
%         if net1_1>0
%             A = diag(1);
%         else 
%             A = diag(0.01);
%         end

        w1_1(1) = w1_1(1) - eta*error_train(j)*(-1)*A'*input(1);
        w1_1(2) = w1_1(2) - eta*error_train(j)*(-1)*A'*(input(1)^2);
        w1_1(3) = w1_1(3) - eta*error_train(j)*(-1)*A'*(input(1)*input(2));
        w1_1(4) = w1_1(4) - eta*error_train(j)*(-1)*A'*(input(2)^2);
        w1_1(5) = w1_1(5) - eta*error_train(j)*(-1)*A'*input(2);
        w1_1b = w1_1b - eta*error_train(j)*(-1)*A'*1;
    end
    
    for j = 1:num_train
        input = data(j, 1:m-1);
        target = data(j, m);
        net1_1 = w1_1(1)*input(1) + w1_1(2)*(input(1))^2 + w1_1(3)*input(2)*input(1) + w1_1(4)*(input(2))^2 + w1_1(5)*input(2) + w1_1b;
        o1_1 = net1_1;

        %%%Relu
%         o1_1 = max(net1_1, 0);

        %%%logsig
%         o1_1 = logsig(net1_1);

        %%%tansig
%         o1 = tansig(net1_1);

        %%%LeakyRelu
%         o1 = max(0.01*net1_1, net1_1);

        output_train(j) = o1_1;
        error_train(j) = target - o1_1;
    end
    
    mse_train(i) = mse(error_train);
    
    for j = 1+num_train:num_test+num_train
        input = data(j, 1:m-1);
        target = data(j, m);
        net1_1 = w1_1(1)*input(1) + w1_1(2)*(input(1))^2 + w1_1(3)*input(2)*input(1) + w1_1(4)*(input(2))^2 + w1_1(5)*input(2) + w1_1b;
        o1_1 = net1_1;

        %%%Relu
%         o1_1 = max(net1_1, 0);

        %%%logsig
%         o1_1 = logsig(net1_1);

        %%%tansig
%         o1 = tansig(net1_1);

        %%%LeakyRelu
%         o1 = max(0.01*net1_1, net1_1);
        
        output_test(j - num_train) = o1_1;
        error_test(j - num_train) = target - o1_1;
    end
    
    mse_test(i) = mse(error_test);
    
   
    figure(1);
    subplot(2, 2, 1),plot(data(1:num_train, 4));
    hold on;
    plot(output_train, 'r', 'linewidth', 1);
    hold off;
    xlabel('Train Data');
    ylabel('Output');

    subplot(2, 2, 2),semilogy(mse_train(1:i));
    hold off;
    xlabel('Epoch');
    ylabel('mse train');
    
    subplot(2, 2, 3),plot(data(num_train+1:num_test+num_train, 4));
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
plotregression(data(1:num_train, 4), output_train);
title('Regression Train');

figure(3);
plotregression(data(num_train+1:num_data, 4), output_test);
title('Regression Test');

mse_train_result = mse_train(epoch)
mse_test_result = mse_test(epoch)