clc
clear
close all

% data_train=xlsread('train.csv');
% data_test=xlsread('test.csv');
data = csvread('train001.csv');

% for ii=1:10
%     data(:,ii)=data(:,ii)/max(data(:,ii));
% end
% clients = 3;
% num_samples_per_client = floor(size(data, 1) / clients);
% client_data = cell(1, clients);
% for client = 1:clients
%     start_index = (client - 1) * num_samples_per_client + 1;
%     if client < clients
%         end_index = client * num_samples_per_client;
%     else
%         end_index = size(data, 1);
%     end
%     client_data{client} = data(start_index:end_index, :);
% end
% data1=client_data{1};data2=client_data{2};data3=client_data{3};
clients = 3;
client_data = cell(1, clients);

% Generate random coefficients that sum up to 1
coefficients = rand(1, clients);
coefficients = coefficients / sum(coefficients);

for client = 1:clients
    % Determine the start and end indices for the current client
    start_index = round(sum(coefficients(1:client-1)) * size(data, 1)) + 1;
    end_index = round(sum(coefficients(1:client)) * size(data, 1));

    % Store the data for the current client
    client_data{client} = data(start_index:end_index, :);
end

data1 = client_data{1};data2 = client_data{2};data3 = client_data{3};

num_data1=size(data1,1);num_data2=size(data2,1);num_data3=size(data3,1);

percent_train=0.75;
num_train1=round(num_data1*percent_train);
num_test1=num_data1-num_train1;

num_train2=round(num_data2*percent_train);
num_test2=num_data2-num_train2;

num_train3=round(num_data3*percent_train);
num_test3=num_data3-num_train3;

n11 = size(data,2)-1;n12 = 50;n13= 20;n14 = 1;
n21 = size(data,2)-1;n22 = 50;n23= 20;n24 = 1;
n31 = size(data,2)-1;n32 = 50;n33= 20;n34 = 1;

eta_nn1 = 0.01;eta_nn2 = 0.01;eta_nn3 = 0.01;
eta_bias = 0.001;
epoch = 10;

a = -1;
b = 1;

w11=unifrnd(a,b,[n12 n11]);net11=zeros(n12,1);o11=zeros(n12,1);
w12=unifrnd(a,b,[n13 n12]);net12=zeros(n13,1);o12=zeros(n13,1);
w13=unifrnd(a,b,[n14 n13]);net13=zeros(n14,1);o13=zeros(n14,1);
w11b=unifrnd(a,b,[1 1]);w12b=unifrnd(a,b,[1 1]);w13b=unifrnd(a,b,[1 1]);

w21=unifrnd(a,b,[n22 n21]);net21=zeros(n22,1);o21=zeros(n22,1);
w22=unifrnd(a,b,[n23 n22]);net22=zeros(n23,1);o22=zeros(n23,1);
w23=unifrnd(a,b,[n24 n23]);net23=zeros(n24,1);o23=zeros(n24,1);
w21b=unifrnd(a,b,[1 1]);w22b=unifrnd(a,b,[1 1]);w23b=unifrnd(a,b,[1 1]);

w31=unifrnd(a,b,[n32 n31]);net31=zeros(n32,1);o31=zeros(n32,1);
w32=unifrnd(a,b,[n33 n32]);net32=zeros(n33,1);o32=zeros(n33,1);
w33=unifrnd(a,b,[n34 n33]);net33=zeros(n34,1);o33=zeros(n34,1);
w31b=unifrnd(a,b,[1 1]);w32b=unifrnd(a,b,[1 1]);w33b=unifrnd(a,b,[1 1]);

mse_train1 = zeros(1,epoch);
mse_train2 = zeros(1,epoch);
mse_train3 = zeros(1,epoch);
mse_test1 = zeros(1,epoch);
mse_test2 = zeros(1,epoch);
mse_test3 = zeros(1,epoch);

for q = 1:5
    for t=1:epoch
        error1=zeros(1,num_train1);
        error2=zeros(1,num_train2);
        error3=zeros(1,num_train3);
        for i=1:num_train1
            %%nn1
            input1=data1(i,2:end);
            net11=w11*input1' + w11b;
            o11=logsig(net11);
            net12=w12*o11 + w12b;
            o12=logsig(net12);
            net13=w13*o12 + w13b;
            o13=round(net13);
            target1=data1(i,1);
            error1(i)=target1-o13;

            A1=diag(o12.*(1-o12));
            B1=diag(o11.*(1-o11));

            w11=w11-eta_nn1*error1(i)*-1*(w13*A1*w12*B1)'*input1;
            w12=w12-eta_nn1*error1(i)*-1*(w13*A1)'*o11';
            w13=w13-eta_nn1*error1(i)*-1*1*o12';

            w11b = w11b - eta_bias*error1(i)*-1*(w13*A1*w12*B1)'*1;
            w12b = w12b - eta_bias*error1(i)*-1*(w13*A1)'*1;
            w13b = w13b - eta_bias*error1(i)*-1*1;
        end
        error_data_train1=zeros(1,num_train1);
        output_data_train1=zeros(1,num_train1);

        for p=1:num_train2
            %%nn2
            input2=data2(p,2:end);
            net21=w21*input2' + w21b;
            o21=logsig(net21);
            net22=w22*o21 + w22b;
            o22=logsig(net22);
            net23=w23*o22 + w23b;
            o23=round(net23);
            target2=data2(p,1);
            error2(p)=target2-o23;

            A2=diag(o22.*(1-o22));
            B2=diag(o21.*(1-o21));

            w21=w21-eta_nn2*error2(p)*-1*(w23*A2*w22*B2)'*input2;
            w22=w22-eta_nn2*error2(p)*-1*(w23*A2)'*o21';
            w23=w23-eta_nn2*error2(p)*-1*1*o22';

            w21b = w21b - eta_bias*error2(p)*-1*(w23*A2*w22*B2)'*1;
            w22b = w22b - eta_bias*error2(p)*-1*(w23*A2)'*1;
            w23b = w23b - eta_bias*error2(p)*-1*1;
        end
        error_data_train2=zeros(1,num_train2);
        output_data_train2=zeros(1,num_train2);

        for k=1:num_train3
            %%nn3
            input3=data3(k,2:end);
            net31=w31*input3' + w31b;
            o31=logsig(net31);
            net32=w32*o31 + w32b;
            o32=logsig(net32);
            net33=w33*o32 + w33b;
            o33=round(net33);
            target3=data3(k,1);
            error3(k)=target3-o33;

            A3=diag(o32.*(1-o32));
            B3=diag(o31.*(1-o31));

            w31=w31-eta_nn3*error3(k)*-1*(w33*A3*w32*B3)'*input3;
            w32=w32-eta_nn3*error3(k)*-1*(w33*A3)'*o31';
            w33=w33-eta_nn3*error3(k)*-1*1*o32';

            w31b = w31b - eta_bias*error3(k)*-1*(w33*A3*w32*B3)'*1;
            w32b = w32b - eta_bias*error3(k)*-1*(w33*A3)'*1;
            w33b = w33b - eta_bias*error3(k)*-1*1;
        end
        error_data_train3=zeros(1,num_train3);
        output_data_train3=zeros(1,num_train3);

        for ii=1:num_train1
            %%nn1 train
            input1=data1(ii,2:end);
            net11=w11*input1' +w11b;
            o11=logsig(net11);
            net12=w12*o11 + w12b;
            o12=logsig(net12);
            net13=w13*o12 + w13b;
            o13=round(net13);
            target1=data1(ii,1);
            output_data_train1(ii)=o13;
            error_data_train1(ii)=target1-o13;
        end
        for pp=1:num_train2
            %%nn2 train
            input2=data2(pp,2:end);
            net21=w21*input2' + w21b;
            o21=logsig(net21);
            net22=w22*o21 + w22b;
            o22=logsig(net22);
            net23=w23*o22 + w23b;
            o23=round(net23);
            target2=data2(pp,1);
            output_data_train2(pp)=o23;
            error_data_train2(pp)=target2-o23;
        end
        for kk=1:num_train3
            %%nn3 train
            input3=data3(kk,2:end);
            net31=w31*input3' + w31b;
            o31=logsig(net31);
            net32=w32*o31 + w32b;
            o32=logsig(net32);
            net33=w33*o32 + w33b;
            o33=round(net33);
            target3=data3(kk,1);
            output_data_train3(kk)=o33;
            error_data_train3(kk)=target3-o33;
        end
        mse_train1(1,t) = mse(error_data_train1);
        mse_train2(1,t) = mse(error_data_train2);
        mse_train3(1,t) = mse(error_data_train3);

        error_data_test1=zeros(1,num_test1);
        output_data_test1=zeros(1,num_test1);

        error_data_test2=zeros(1,num_test2);
        output_data_test2=zeros(1,num_test2);

        error_data_test3=zeros(1,num_test3);
        output_data_test3=zeros(1,num_test3);

        for iii=1:num_test1
            %%nn1 test
            input1=data1(num_test1+iii,2:end);
            net11=w11*input1' + w11b;
            o11=logsig(net11);
            net12=w12*o11 + w12b;
            o12=logsig(net12);
            net13=w13*o12 + w13b;
            o13=round(net13);
            target1=data(num_test1+iii,1);
            output_data_test1(iii)=o13;
            error_data_test1(iii)=target1-o13;
        end
        for ppp=1:num_test2
            %%nn2 test
            input2=data2(num_test2+ppp,2:end);
            net21=w21*input2' + w21b;
            o21=logsig(net21);
            net22=w22*o21 + w22b;
            o22=logsig(net22);
            net23=w23*o22 + w23b;
            o23=round(net23);
            target2=data2(num_test2+ppp,1);
            output_data_test2(ppp)=o23;
            error_data_test2(ppp)=target2-o23;
        end
        for kkk=1:num_test3
            %%nn3 test
            input3=data3(num_test3+kkk,2:end);
            net31=w31*input3' + w31b;
            o31=logsig(net31);
            net32=w32*o31 + w32b;
            o32=logsig(net32);
            net33=w33*o32 + w33b;
            o33=round(net33);
            target3=data3(num_test3+kkk,1);
            output_data_test3(kkk)=o33;
            error_data_test3(kkk)=target3-o33;
        end
        mse_test1(1,t)=mse(error_data_test1);
        mse_test2(1,t)=mse(error_data_test2);
        mse_test3(1,t)=mse(error_data_test3);
    end

    wi1 = (w11 + w21 + w31)/3;
    wi2 = (w12 + w22 + w32)/3;
    wi3 = (w13 + w23 + w33)/3;
    w11 = wi1; w21 = wi1; w31 = wi1;
    w12 = wi2; w22 = wi2; w32 = wi2;
    w13 = wi3; w23 = wi3; w33 = wi3;

    wi1b = (w11b + w21b + w31b)/3;
    wi2b = (w12b + w22b + w32b)/3;
    wi3b = (w13b + w23b + w33b)/3;

    w11b = wi1b; w21b = wi1b; w31b = wi1b;
    w12b = wi2b; w22b = wi2b; w32b = wi2b;
    w13b = wi3b; w23b = wi3b; w33b = wi3b;
end

otuput_train_nn=output_data_train1;
otuput_train_target=data1(:,1);

figure(1);
subplot(2,2,1),plot(data1(i,2:end),'-sr');
hold on;
subplot(2,2,1),plot(output_data_train1,'-*b');
hold off;

subplot(2,2,3),plot(data1(i,2:end),'-sr');
hold on;
subplot(2,2,3),plot(output_data_test1,'-*b');
hold off;

subplot(2,2,2),plot(mse_train1(1,t),'-r');
subplot(2,2,4),plot(mse_test1(1,t),'-r');