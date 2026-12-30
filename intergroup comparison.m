%% ============================================================
%  HC vs MDD / HC vs SZ: connection-level SC comparison
%  Inputs  (data/):
%    sc.mat (hc), mdd_sc.mat (mdd), sz.mat (sz), params246.mat
%  Outputs (results/):
%    hcvsmdd_p.mat, hcvsmdd_eta2.mat, hcvsmdd_cohens_d.mat
%    hcvssz_p.mat, hcvssz_eta2.mat, hcvssz_cohens_d.mat
%    group masks / NIfTI maps
%  ============================================================
clear; clc;

dataDir = 'data';
outDir  = 'results';
if ~exist(outDir, 'dir'), mkdir(outDir); end

load(fullfile(dataDir, 'sc.mat'));        hc  = sc;
load(fullfile(dataDir, 'mdd_sc.mat'));    mdd = mdd_sc;
load(fullfile(dataDir, 'sz.mat'));        sz  = sz_sc;
load(fullfile(dataDir, 'params246.mat')); params246 = params246;

%% ----------------------------
%  1. IQR outlier replacement + K-S normality
%  ----------------------------
groups = {'hc', hc; 'mdd', mdd; 'sz', sz};
for g = 1:size(groups, 1)
    name = groups{g, 1};
    X = groups{g, 2};
    normalP = ones(246, 246);

    for i = 1:246
        for j = 1:246
            v = squeeze(X(i, j, :));
            v2 = v;
            Q1 = prctile(v, 25);
            Q3 = prctile(v, 75);
            IQR = Q3 - Q1;
            lb = Q1 - 1.5 * IQR;
            ub = Q3 + 1.5 * IQR;
            outIdx = find(v < lb | v > ub);
            for n = 1:length(outIdx)
                v2(outIdx(n)) = mean(v);
            end
            X(i, j, :) = v2;
            X(j, i, :) = v2;
        end
    end

    for i = 2:246
        for j = 1:i-1
            v = squeeze(X(i, j, :));
            if length(unique(v)) <= 1
                normalP(i, j) = 1;
            else
                [~, normalP(i, j)] = kstest((v - mean(v)) / std(v));
            end
        end
    end
    eval([name ' = X;']);
    eval([name '_normal_p246 = normalP;']);
    fprintf('%s non-normal connections: %d\n', name, sum(normalP(:) < 0.05));
end
clear X v v2 normalP Q1 Q3 IQR lb ub outIdx n i j groups g name

hc_mdd_unnormal_p246 = +((mdd_normal_p246 < 0.05) + (hc_normal_p246 < 0.05) > 0);
hc_sz_unnormal_p246  = +((sz_normal_p246  < 0.05) + (hc_normal_p246 < 0.05) > 0);
fprintf('HC-MDD non-normal: %d; HC-SZ non-normal: %d\n', ...
    sum(hc_mdd_unnormal_p246(:)), sum(hc_sz_unnormal_p246(:)));

%% ----------------------------
%  2. Subnetwork mask
%  ----------------------------
thrp = 20;
threshold = prctile(abs(params246(params246 ~= 0)), 100 - thrp);
param246mask = squeeze( ...
    (abs(squeeze(params246(1,:,:))) > threshold) + ...
    (abs(squeeze(params246(2,:,:))) > threshold) + ...
    (abs(squeeze(params246(3,:,:))) > threshold) + ...
    (abs(squeeze(params246(4,:,:))) > threshold) + ...
    (abs(squeeze(params246(5,:,:))) > threshold)) > 0;

%% ----------------------------
%  3. HC vs MDD
%  ----------------------------
hc2  = hc  / mean(hc(:));
mdd2 = mdd / mean(mdd(:));
mask = param246mask;

hcvsmdd_sig = zeros(246, 246);
eta2 = zeros(246, 246);
cohens_d = zeros(246, 246);
hcvsmdd_p = nan(246, 246);
group = [ones(size(hc, 3), 1); zeros(size(mdd, 3), 1)];

for i = 2:246
    for j = 1:i-1
        if mask(i, j) > 0 && hc_mdd_unnormal_p246(i, j) == 0
            hci  = squeeze(hc2(i, j, :));
            mddi = squeeze(mdd2(i, j, :));
            T = table([hci; mddi], group, 'VariableNames', {'Data', 'Group'});
            mdl = fitlm(T, 'Data ~ Group');
            anova_results = anova(mdl, 'summary');
            hcvsmdd_p(i, j) = mdl.anova{1, 5};
            if mdl.anova{1, 5} < 0.05
                SS_total = anova_results.SumSq(1);
                SS_group = anova_results.SumSq(2);
                eta2(i, j) = SS_group / SS_total;
                s_pooled = sqrt(((length(hci) - 1) * std(hci)^2 + ...
                                 (length(mddi) - 1) * std(mddi)^2) / ...
                                (length(hci) + length(mddi) - 2));
                cohens_d(i, j) = abs(mean(hci) - mean(mddi)) / s_pooled;
                if cohens_d(i, j) > 0.8
                    if mean(hci) > mean(mddi)
                        hcvsmdd_sig(i, j) = 1;
                    else
                        hcvsmdd_sig(i, j) = -1;
                    end
                end
            end
        end
    end
end

hcvsmdd_p2 = hcvsmdd_p;
hcvsmdd_p2(hcvsmdd_p2 > 0.05) = NaN;

save(fullfile(outDir, 'hcvsmdd_p.mat'), 'hcvsmdd_p');
save(fullfile(outDir, 'hcvsmdd_eta2.mat'), 'eta2');
save(fullfile(outDir, 'hcvsmdd_cohens_d.mat'), 'cohens_d');

% FDR within subnetwork connections
valid_mask = ~isnan(hcvsmdd_p) .* param246mask;
idx = valid_mask > 0;
p_vec = hcvsmdd_p(idx);
m = numel(p_vec);
[~, sortIdx] = sort(p_vec);
sorted_p = p_vec(sortIdx);
rank = (1:m)';
q_sorted = sorted_p .* m ./ rank;
q_sorted = min(q_sorted, 1);
for i = m-1:-1:1
    q_sorted(i) = min(q_sorted(i), q_sorted(i+1));
end
q_vec = nan(size(p_vec));
q_vec(sortIdx) = q_sorted;
q_mat = nan(size(valid_mask));
q_mat(idx) = q_vec;
sig_mask_mdd = q_mat < 0.05;
fprintf('HC-MDD FDR-significant connections: %d\n', sum(sig_mask_mdd(:)));

% Save NIfTI maps
if exist(fullfile(dataDir, 'BN_Atlas_246_2mm.nii.gz'), 'file')
    info = load_untouch_nii(fullfile(dataDir, 'BN_Atlas_246_2mm.nii.gz'));
    im = info.img;
    labels = {'pub', 'pri', 'rum', 'ref', 'sex'};
    for n = 1:5
        tmp = (abs(squeeze(params246(n,:,:))) > threshold) .* ...
              (abs(hcvsmdd_sig) > 0) .* (sig_mask_mdd > 0);
        tmp = tmp + tmp';
        tmp = tmp .* (hcvsmdd_sig < 0);
        im2 = zeros(size(im));
        for i = 1:246
            if i <= 123
                im2(im == (i * 2 - 1)) = sum(tmp(i, :));
            else
                im2(im == ((i - 123) * 2)) = sum(tmp(i, :));
            end
        end
        info.hdr.dime.cal_max = max(im2(:));
        info.hdr.dime.cal_min = min(im2(:));
        info.hdr.dime.datatype = 16;
        info.hdr.dime.bitpix = 32;
        info.img = im2;
        save_untouch_nii(info, fullfile(outDir, ...
            ['con2node_number_' labels{n} '_hcvsmdd_mdd_top20.nii.gz']));
    end
end

%% ----------------------------
%  4. HC vs SZ
%  ----------------------------
hc2 = hc / mean(hc(:));
sz2 = sz / mean(sz(:));

hcvssz_sig = zeros(246, 246);
eta2 = zeros(246, 246);
cohens_d = zeros(246, 246);
hcvssz_p = nan(246, 246);
group = [ones(size(hc, 3), 1); zeros(size(sz, 3), 1)];

for i = 2:246
    for j = 1:i-1
        if mask(i, j) > 0 && hc_sz_unnormal_p246(i, j) == 0
            hci = squeeze(hc2(i, j, :));
            szi = squeeze(sz2(i, j, :));
            T = table([hci; szi], group, 'VariableNames', {'Data', 'Group'});
            mdl = fitlm(T, 'Data ~ Group');
            anova_results = anova(mdl, 'summary');
            hcvssz_p(i, j) = mdl.anova{1, 5};
            if mdl.anova{1, 5} < 0.05
                SS_total = anova_results.SumSq(1);
                SS_group = anova_results.SumSq(2);
                eta2(i, j) = SS_group / SS_total;
                s_pooled = sqrt(((length(hci) - 1) * std(hci)^2 + ...
                                 (length(szi) - 1) * std(szi)^2) / ...
                                (length(hci) + length(szi) - 2));
                cohens_d(i, j) = abs(mean(hci) - mean(szi)) / s_pooled;
                if cohens_d(i, j) > 0.8
                    if mean(hci) > mean(szi)
                        hcvssz_sig(i, j) = 1;
                    else
                        hcvssz_sig(i, j) = -1;
                    end
                end
            end
        end
    end
end

hcvssz_p2 = hcvssz_p;
hcvssz_p2(hcvssz_p2 > 0.05) = NaN;

save(fullfile(outDir, 'hcvssz_p.mat'), 'hcvssz_p');
save(fullfile(outDir, 'hcvssz_eta2.mat'), 'eta2');
save(fullfile(outDir, 'hcvssz_cohens_d.mat'), 'cohens_d');

valid_mask = ~isnan(hcvssz_p) .* param246mask;
idx = valid_mask > 0;
p_vec = hcvssz_p(idx);
m = numel(p_vec);
[~, sortIdx] = sort(p_vec);
sorted_p = p_vec(sortIdx);
rank = (1:m)';
q_sorted = sorted_p .* m ./ rank;
q_sorted = min(q_sorted, 1);
for i = m-1:-1:1
    q_sorted(i) = min(q_sorted(i), q_sorted(i+1));
end
q_vec = nan(size(p_vec));
q_vec(sortIdx) = q_sorted;
q_mat = nan(size(valid_mask));
q_mat(idx) = q_vec;
sig_mask_sz = q_mat < 0.05;
fprintf('HC-SZ FDR-significant connections: %d\n', sum(sig_mask_sz(:)));

if exist(fullfile(dataDir, 'BN_Atlas_246_2mm.nii.gz'), 'file')
    info = load_untouch_nii(fullfile(dataDir, 'BN_Atlas_246_2mm.nii.gz'));
    im = info.img;
    labels = {'pub', 'pri', 'rum', 'ref', 'sex'};
    for n = 1:5
        tmp = (abs(squeeze(params246(n,:,:))) > threshold) .* ...
              (abs(hcvssz_sig) > 0) .* (sig_mask_sz > 0);
        tmp = tmp + tmp';
        tmp = tmp .* hcvssz_sig;
        im2 = zeros(size(im));
        for i = 1:246
            if i <= 123
                im2(im == (i * 2 - 1)) = sum(tmp(i, :));
            else
                im2(im == ((i - 123) * 2)) = sum(tmp(i, :));
            end
        end
        info.hdr.dime.cal_max = max(im2(:));
        info.hdr.dime.cal_min = min(im2(:));
        info.hdr.dime.datatype = 16;
        info.hdr.dime.bitpix = 32;
        info.img = im2;
        save_untouch_nii(info, fullfile(outDir, ...
            ['con2node_number_' labels{n} '_hc-sz_top20.nii.gz']));
    end
end

%% ----------------------------
%  5. Save masks
%  ----------------------------
save(fullfile(outDir, 'group_masks.mat'), ...
    'hc_mdd_unnormal_p246', 'hc_sz_unnormal_p246', ...
    'sig_mask_mdd', 'sig_mask_sz', 'threshold');