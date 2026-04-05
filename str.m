clc; clear; close all;

%% ================= STEP 1: LOAD SHM DATA =================

rootFolder = uigetdir();

folders = dir(rootFolder);
folders = folders([folders.isdir]);
folders = folders(~ismember({folders.name}, {'.','..'}));

signals = {};
label_values = [];

for i = 1:length(folders)
    
    classFolder = fullfile(rootFolder, folders(i).name);
    files = dir(fullfile(classFolder, '*.csv'));
    
    for j = 1:length(files)
        
        filepath = fullfile(files(j).folder, files(j).name);
        data = readmatrix(filepath);
        
        if size(data,2) == 1
            signal = data(:,1);
        else
            signal = data(:,end);
        end
        
        signal = signal(~isnan(signal));
        
        signals{end+1} = signal;
        label_values(end+1) = str2double(folders(i).name);
    end
end

disp(['Total SHM signals: ', num2str(length(signals))]);

%% ================= STEP 2: FIXED LENGTH =================

max_len = 2000;
X = zeros(length(signals), max_len);

for i = 1:length(signals)
    
    sig = signals{i};
    
    if length(sig) >= max_len
        X(i,:) = sig(1:max_len);
    else
        X(i,1:length(sig)) = sig;
    end
end

%% ================= STEP 3: FEATURE EXTRACTION =================

fs = 200;
target_fs = 2000;
numCoeffs = 12;

numSamples = size(X,1);
features = [];

for i = 1:numSamples
    
    sig = X(i,:)';
    
    % ---------- PREPROCESS ----------
    sig = sig - mean(sig);
    
    s = std(sig);
    if s < 1e-6
        sig = sig + 1e-3 * randn(size(sig));
        s = std(sig);
    end
    sig = sig / s;
    
    sig = sig * 10;
    sig = filter([1 -0.95],1,sig);
    
    %% ---------- RESAMPLE ----------
    sig_mfcc = resample(sig, target_fs, fs);
    
    %% ---------- MFCC (MULTI-RESOLUTION) ----------
    mfcc1 = mfcc(sig_mfcc, target_fs, ...
        'NumCoeffs', numCoeffs, ...
        'Window', hamming(128,'periodic'), ...
        'OverlapLength', 64);
    
    mfcc2 = mfcc(sig_mfcc, target_fs, ...
        'NumCoeffs', numCoeffs, ...
        'Window', hamming(256,'periodic'), ...
        'OverlapLength', 128);
    
    mfcc3 = mfcc(sig_mfcc, target_fs, ...
        'NumCoeffs', numCoeffs, ...
        'Window', hamming(512,'periodic'), ...
        'OverlapLength', 256);
    
    %% ---------- SPECTRAL FEATURE ----------
    S = abs(fft(sig));
    spec_kurt = kurtosis(S);
    
    %% ---------- WAVELET FEATURE ----------
    [c,l] = wavedec(sig,3,'db4');
    E1 = sum(c(l(1):l(2)).^2);
    E2 = sum(c(l(2):l(3)).^2);
    E3 = sum(c(l(3):l(4)).^2);
    
    %% ---------- ENVELOPE ----------
    env = abs(hilbert(sig));
    
    %% ---------- FINAL FEATURE ----------
    feat = [ ...
        mean(mfcc1) std(mfcc1) ...
        mean(mfcc2) std(mfcc2) ...
        mean(mfcc3) std(mfcc3) ...
        spec_kurt ...
        E1 E2 E3 ...
        mean(env) std(env) max(env) ...
    ];
    
    features(i,1:length(feat)) = feat;
end

features(~isfinite(features)) = 0;
features = zscore(features);

disp('Hybrid feature extraction done');

%% ================= STEP 4: AUTOENCODER =================

hiddenSize = 20;

autoenc = trainAutoencoder(features', hiddenSize, ...
    'MaxEpochs',100, ...
    'L2WeightRegularization',0.001, ...
    'SparsityRegularization',4, ...
    'SparsityProportion',0.1);

encoded_features = encode(autoenc, features')';

%% ---------- FEATURE FUSION ----------
final_features = [features encoded_features];

%% ================= STEP 5: REGRESSION =================

mdl = fitrensemble(final_features, label_values, ...
    'Method','LSBoost', ...
    'NumLearningCycles',200);

%% ================= STEP 6: CROSS VALIDATION =================

cvmdl = crossval(mdl, 'KFold', 5);

pred = kfoldPredict(cvmdl);
true = label_values(:);

rmse = sqrt(mean((pred - true).^2));
mae  = mean(abs(pred - true));

disp(['SHM Hybrid+AI RMSE: ', num2str(rmse)]);
disp(['SHM Hybrid+AI MAE: ', num2str(mae)]);

%% ================= STEP 7: PLOT =================

figure;
scatter(true, pred, 'filled');
hold on;
plot([min(true) max(true)], [min(true) max(true)], 'r','LineWidth',2);
xlabel('True');
ylabel('Predicted');
title('SHM → SHM (Hybrid + Autoencoder)');
grid on;
