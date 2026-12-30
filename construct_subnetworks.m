%% ============================================================
%  construct_self_awareness_subnetworks.m
%  Stepwise backward robust regression across whole-brain SC
%
%  Data layout:
%    data/sex.txt
%    data/public_score.txt
%    data/private_score.txt
%    data/rumination_score.txt
%    data/reflection_score.txt
%    data/BNlabel.txt
%    data/list.txt
%    SC/<subject>/bn_network/fdt_network_matrix
%    SC/<subject>/bn_network/waytotal
%
%  Outputs:
%    results/params246.mat
%    results/masks_*.mat
%  ============================================================
clear; clc;

dataDir = 'data';
outDir  = 'results';
if ~exist(outDir, 'dir'), mkdir(outDir); end

%% ----------------------------
%  1. Behavioural scores
%  ----------------------------
sex      = load(fullfile(dataDir, 'sex.txt'));
pubscore = load(fullfile(dataDir, 'public_score.txt'));
priscore = load(fullfile(dataDir, 'private_score.txt'));
rumscore = load(fullfile(dataDir, 'rumination_score.txt'));
refscore = load(fullfile(dataDir, 'reflection_score.txt'));
data = [pubscore, priscore, rumscore, refscore, sex];

data_standardized = zscore(data);
corr_matrix = corrcoef(data_standardized);
disp('Pearson correlation matrix:'); disp(corr_matrix);

%% ----------------------------
%  2. SC matrices
%  ----------------------------
BNlabel = textread(fullfile(dataDir, 'BNlabel.txt'), '%s');
subs    = textread(fullfile(dataDir, 'list.txt'), '%s');
sc = zeros(246, 246, length(subs));

for subn = 1:length(subs)
    sub = subs{subn};
    sci = load(fullfile('SC', sub, 'bn_network', 'fdt_network_matrix'));
    vn  = load(fullfile('SC', sub, 'bn_network', 'waytotal'));
    sc2 = (sci + sci') / 2;
    for i = 1:size(sci, 1)
        for j = 1:size(sci, 2)
            vnij = (vn(i) + vn(j)) / 2;
            sc(i, j, subn) = sc2(i, j) / vnij;
        end
    end
end
clear sc2 sci vn vnij subn

%% ----------------------------
%  3. VIF
%  ----------------------------
n_vars = size(data, 2);
vif = zeros(1, n_vars);
for i = 1:n_vars
    y = data(:, i);
    x = data(:, setdiff(1:n_vars, i));
    model = fitlm(x, y);
    r_squared = model.Rsquared.Ordinary;
    vif(i) = 1 / (1 - r_squared);
end
variable_names = {'PubS', 'PriS', 'SRum', 'SRef', 'Sex'};
fprintf('Variance inflation factors (VIF):\n');
for i = 1:n_vars
    fprintf('%s: %.2f\n', variable_names{i}, vif(i));
end
clear n_vars i y x model r_squared variable_names

params246 = zeros(5, size(sc, 1), size(sc, 2));
sampnum = 41;

%% ----------------------------
%  4. 1234
%  ----------------------------
varnum = 4;
multifitlmby1234 = zeros(size(sc, 1), size(sc, 2));
multifitlmby1234_unnormal = zeros(size(sc, 1), size(sc, 2));
cooksd = zeros(size(sc, 1), size(sc, 2));
addsex1234 = zeros(size(sc, 1), size(sc, 2));

for i = 2:size(sc, 1)
    for j = 1:i-1
        mdl = fitlm(zscore([pubscore, priscore, rumscore, refscore, sex]), ...
                    zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
        tmp = table2array(mdl.Coefficients(2:5, 4));
        if sum(tmp < 0.05) == 4, multifitlmby1234(i, j) = 1; end
        mdl = fitlm(zscore([pubscore, priscore, rumscore, refscore]), ...
                    zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
        tmp = table2array(mdl.Coefficients(2:5, 4));
        if sum(tmp < 0.05) == 4, multifitlmby1234(i, j) = 1; end
    end
end

warning off;
for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby1234(i, j) == 1
            mdl0 = fitlm(zscore([pubscore, priscore, rumscore, refscore]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            mdl  = fitlm(zscore([pubscore, priscore, rumscore, refscore, sex]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            if (table2array(mdl.Coefficients(6, 4)) > 0.05) && ...
               (abs(mdl.Rsquared.Adjusted - mdl0.Rsquared.Adjusted) / mdl.Rsquared.Adjusted < 0.05 || ...
                mdl.ModelCriterion.AIC > mdl0.ModelCriterion.AIC || ...
                mdl.ModelCriterion.BIC > mdl0.ModelCriterion.BIC || ...
                mdl.RMSE > mdl0.RMSE)
                tmp = table2array(mdl0.Coefficients(2:5, 4));
                if sum(tmp < 0.05) < 4
                    multifitlmby1234(i, j) = 0;
                else
                    residuals = mdl0.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby1234(i, j) = 0;
                        multifitlmby1234_unnormal(i, j) = 1;
                        params246(:, i, j) = NaN;
                    else
                        params246(1, i, j) = table2array(mdl0.Coefficients(2, 1));
                        params246(2, i, j) = table2array(mdl0.Coefficients(3, 1));
                        params246(3, i, j) = table2array(mdl0.Coefficients(4, 1));
                        params246(4, i, j) = table2array(mdl0.Coefficients(5, 1));
                    end
                end
            else
                tmp = table2array(mdl.Coefficients(2:5, 4));
                if sum(tmp < 0.05) < 4
                    multifitlmby1234(i, j) = 0;
                else
                    residuals = mdl.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby1234(i, j) = 0;
                        multifitlmby1234_unnormal(i, j) = 1;
                        params246(:, i, j) = NaN;
                    else
                        addsex1234(i, j) = 1;
                        params246(1, i, j) = table2array(mdl.Coefficients(2, 1));
                        params246(2, i, j) = table2array(mdl.Coefficients(3, 1));
                        params246(3, i, j) = table2array(mdl.Coefficients(4, 1));
                        params246(4, i, j) = table2array(mdl.Coefficients(5, 1));
                        params246(5, i, j) = table2array(mdl.Coefficients(6, 1));
                    end
                end
            end
        end
    end
end

%% ----------------------------
%  5. 123
%  ----------------------------
varnum = 3;
multifitlmby123 = zeros(size(sc, 1), size(sc, 2));
multifitlmby123_unnormal = zeros(size(sc, 1), size(sc, 2));
cooksd123 = zeros(size(sc, 1), size(sc, 2));
DW123 = zeros(size(sc, 1), size(sc, 2));
addsex123 = zeros(size(sc, 1), size(sc, 2));

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby1234(i, j) == 0
            mdl = fitlm(zscore([pubscore, priscore, rumscore, sex]), ...
                        zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2:4, 4));
            if sum(tmp < 0.05) == 3, multifitlmby123(i, j) = 1; end
            mdl = fitlm(zscore([pubscore, priscore, rumscore]), ...
                        zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2:4, 4));
            if sum(tmp < 0.05) == 3, multifitlmby123(i, j) = 1; end
        end
    end
end

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby123(i, j) == 1
            mdl0 = fitlm(zscore([pubscore, priscore, rumscore]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            mdl  = fitlm(zscore([pubscore, priscore, rumscore, sex]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            if (table2array(mdl.Coefficients(5, 4)) > 0.05) && ...
               (abs(mdl.Rsquared.Adjusted - mdl0.Rsquared.Adjusted) / mdl.Rsquared.Adjusted < 0.05 || ...
                mdl.ModelCriterion.AIC > mdl0.ModelCriterion.AIC || ...
                mdl.ModelCriterion.BIC > mdl0.ModelCriterion.BIC || ...
                mdl.RMSE > mdl0.RMSE)
                tmp = table2array(mdl0.Coefficients(2:4, 4));
                cooksd(i, j) = (sampnum - sum(+(mdl0.Diagnostics.CooksDistance > varnum / sampnum))) < 30;
                if sum(tmp < 0.05) < 3
                    multifitlmby123(i, j) = 0;
                else
                    residuals = mdl0.Residuals.Raw;
                    DW_statistic = sum(diff(residuals).^2) / sum(residuals.^2);
                    if (DW_statistic < 1.5) || (DW_statistic > 2.5), DW123(i, j) = 1; end
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby123(i, j) = 0;
                        multifitlmby123_unnormal(i, j) = 1;
                        cooksd(i, j) = 0;
                        params246(:, i, j) = NaN;
                    else
                        outliers = find(mdl0.Diagnostics.CooksDistance > varnum / sampnum);
                        if isempty(outliers)
                            params246(1, i, j) = table2array(mdl0.Coefficients(2, 1));
                            params246(2, i, j) = table2array(mdl0.Coefficients(3, 1));
                            params246(3, i, j) = table2array(mdl0.Coefficients(4, 1));
                        else
                            x = zscore([pubscore, priscore, rumscore]);
                            y = zscore(squeeze(sc(i, j, :)));
                            for n = outliers'
                                x_tmp = x; y_tmp = y;
                                x_tmp(n, :) = []; y_tmp(n) = [];
                                mdl_temp = fitlm(x_tmp, y_tmp, 'RobustOpts', 'on');
                                y(n) = predict(mdl_temp, x(n, :));
                            end
                            mdl0 = fitlm(x, y, 'RobustOpts', 'on');
                            params246(1, i, j) = table2array(mdl0.Coefficients(2, 1));
                            params246(2, i, j) = table2array(mdl0.Coefficients(3, 1));
                            params246(3, i, j) = table2array(mdl0.Coefficients(4, 1));
                        end
                    end
                end
            else
                cooksd(i, j) = (sampnum - sum(+(mdl.Diagnostics.CooksDistance > (varnum + 1) / sampnum))) < 40;
                tmp = table2array(mdl.Coefficients(2:4, 4));
                if sum(tmp < 0.05) < 3
                    multifitlmby123(i, j) = 0;
                else
                    residuals = mdl.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby123(i, j) = 0;
                        multifitlmby123_unnormal(i, j) = 1;
                        cooksd(i, j) = 0;
                        params246(:, i, j) = NaN;
                    else
                        addsex123(i, j) = 1;
                        outliers = find(mdl.Diagnostics.CooksDistance > (varnum + 1) / sampnum);
                        if isempty(outliers)
                            params246(1, i, j) = table2array(mdl.Coefficients(2, 1));
                            params246(2, i, j) = table2array(mdl.Coefficients(3, 1));
                            params246(3, i, j) = table2array(mdl.Coefficients(4, 1));
                            params246(5, i, j) = table2array(mdl.Coefficients(5, 1));
                        else
                            x = zscore([pubscore, priscore, rumscore, sex]);
                            y = zscore(squeeze(sc(i, j, :)));
                            for n = outliers'
                                x_tmp = x; y_tmp = y;
                                x_tmp(n, :) = []; y_tmp(n) = [];
                                mdl_temp = fitlm(x_tmp, y_tmp, 'RobustOpts', 'on');
                                y(n) = predict(mdl_temp, x(n, :));
                            end
                            mdl = fitlm(x, y, 'RobustOpts', 'on');
                            params246(1, i, j) = table2array(mdl.Coefficients(2, 1));
                            params246(2, i, j) = table2array(mdl.Coefficients(3, 1));
                            params246(3, i, j) = table2array(mdl.Coefficients(4, 1));
                            params246(5, i, j) = table2array(mdl.Coefficients(5, 1));
                        end
                    end
                end
            end
        end
    end
end

%% ----------------------------
%  6. 124
%  ----------------------------
multifitlmby124 = zeros(size(sc, 1), size(sc, 2));
multifitlmby124_unnormal = zeros(size(sc, 1), size(sc, 2));
addsex124 = zeros(size(sc, 1), size(sc, 2));

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby1234(i, j) == 0
            mdl = fitlm(zscore([pubscore, priscore, refscore, sex]), ...
                        zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2:4, 4));
            if sum(tmp < 0.05) == 3, multifitlmby124(i, j) = 1; end
            mdl = fitlm(zscore([pubscore, priscore, refscore]), ...
                        zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2:4, 4));
            if sum(tmp < 0.05) == 3, multifitlmby124(i, j) = 1; end
        end
    end
end

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby124(i, j) == 1
            mdl0 = fitlm(zscore([pubscore, priscore, refscore]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            mdl  = fitlm(zscore([pubscore, priscore, refscore, sex]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            if (table2array(mdl.Coefficients(5, 4)) > 0.05) && ...
               (abs(mdl.Rsquared.Adjusted - mdl0.Rsquared.Adjusted) / mdl.Rsquared.Adjusted < 0.05 || ...
                mdl.ModelCriterion.AIC > mdl0.ModelCriterion.AIC || ...
                mdl.ModelCriterion.BIC > mdl0.ModelCriterion.BIC || ...
                mdl.RMSE > mdl0.RMSE)
                tmp = table2array(mdl0.Coefficients(2:4, 4));
                if sum(tmp < 0.05) < 3
                    multifitlmby124(i, j) = 0;
                else
                    residuals = mdl0.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby124(i, j) = 0;
                        multifitlmby124_unnormal(i, j) = 1;
                        params246(:, i, j) = NaN;
                    else
                        params246(1, i, j) = table2array(mdl0.Coefficients(2, 1));
                        params246(2, i, j) = table2array(mdl0.Coefficients(3, 1));
                        params246(4, i, j) = table2array(mdl0.Coefficients(4, 1));
                    end
                end
            else
                tmp = table2array(mdl.Coefficients(2:4, 4));
                if sum(tmp < 0.05) < 3
                    multifitlmby124(i, j) = 0;
                else
                    residuals = mdl.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby124(i, j) = 0;
                        multifitlmby124_unnormal(i, j) = 1;
                        params246(:, i, j) = NaN;
                    else
                        addsex124(i, j) = 1;
                        params246(1, i, j) = table2array(mdl.Coefficients(2, 1));
                        params246(2, i, j) = table2array(mdl.Coefficients(3, 1));
                        params246(4, i, j) = table2array(mdl.Coefficients(4, 1));
                        params246(5, i, j) = table2array(mdl.Coefficients(5, 1));
                    end
                end
            end
        end
    end
end

%% ----------------------------
%  7. 134
%  ----------------------------
multifitlmby134 = zeros(size(sc, 1), size(sc, 2));
multifitlmby134_unnormal = zeros(size(sc, 1), size(sc, 2));
addsex134 = zeros(size(sc, 1), size(sc, 2));

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby1234(i, j) == 0
            mdl = fitlm(zscore([pubscore, rumscore, refscore, sex]), ...
                        zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2:4, 4));
            if sum(tmp < 0.05) == 3, multifitlmby134(i, j) = 1; end
            mdl = fitlm(zscore([pubscore, rumscore, refscore]), ...
                        zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2:4, 4));
            if sum(tmp < 0.05) == 3, multifitlmby134(i, j) = 1; end
        end
    end
end

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby134(i, j) == 1
            mdl0 = fitlm(zscore([pubscore, rumscore, refscore]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            mdl  = fitlm(zscore([pubscore, rumscore, refscore, sex]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            if (table2array(mdl.Coefficients(5, 4)) > 0.05) && ...
               (abs(mdl.Rsquared.Adjusted - mdl0.Rsquared.Adjusted) / mdl.Rsquared.Adjusted < 0.05 || ...
                mdl.ModelCriterion.AIC > mdl0.ModelCriterion.AIC || ...
                mdl.ModelCriterion.BIC > mdl0.ModelCriterion.BIC || ...
                mdl.RMSE > mdl0.RMSE)
                tmp = table2array(mdl0.Coefficients(2:4, 4));
                if sum(tmp < 0.05) < 3
                    multifitlmby134(i, j) = 0;
                else
                    residuals = mdl0.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby134(i, j) = 0;
                        multifitlmby134_unnormal(i, j) = 1;
                        params246(:, i, j) = NaN;
                    else
                        params246(1, i, j) = table2array(mdl0.Coefficients(2, 1));
                        params246(3, i, j) = table2array(mdl0.Coefficients(3, 1));
                        params246(4, i, j) = table2array(mdl0.Coefficients(4, 1));
                    end
                end
            else
                tmp = table2array(mdl.Coefficients(2:4, 4));
                if sum(tmp < 0.05) < 3
                    multifitlmby134(i, j) = 0;
                else
                    residuals = mdl.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby134(i, j) = 0;
                        multifitlmby134_unnormal(i, j) = 1;
                        params246(:, i, j) = NaN;
                    else
                        addsex134(i, j) = 1;
                        params246(1, i, j) = table2array(mdl.Coefficients(2, 1));
                        params246(3, i, j) = table2array(mdl.Coefficients(3, 1));
                        params246(4, i, j) = table2array(mdl.Coefficients(4, 1));
                        params246(5, i, j) = table2array(mdl.Coefficients(5, 1));
                    end
                end
            end
        end
    end
end

%% ----------------------------
%  8. 234
%  ----------------------------
multifitlmby234 = zeros(size(sc, 1), size(sc, 2));
multifitlmby234_unnormal = zeros(size(sc, 1), size(sc, 2));
addsex234 = zeros(size(sc, 1), size(sc, 2));

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby1234(i, j) == 0
            mdl = fitlm(zscore([priscore, rumscore, refscore, sex]), ...
                        zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2:4, 4));
            if sum(tmp < 0.05) == 3, multifitlmby234(i, j) = 1; end
            mdl = fitlm(zscore([priscore, rumscore, refscore]), ...
                        zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2:4, 4));
            if sum(tmp < 0.05) == 3, multifitlmby234(i, j) = 1; end
        end
    end
end

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby234(i, j) == 1
            mdl0 = fitlm(zscore([priscore, rumscore, refscore]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            mdl  = fitlm(zscore([priscore, rumscore, refscore, sex]), ...
                         zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            if (table2array(mdl.Coefficients(5, 4)) > 0.05) && ...
               (abs(mdl.Rsquared.Adjusted - mdl0.Rsquared.Adjusted) / mdl.Rsquared.Adjusted < 0.05 || ...
                mdl.ModelCriterion.AIC > mdl0.ModelCriterion.AIC || ...
                mdl.ModelCriterion.BIC > mdl0.ModelCriterion.BIC || ...
                mdl.RMSE > mdl0.RMSE)
                tmp = table2array(mdl0.Coefficients(2:4, 4));
                if sum(tmp < 0.05) < 3
                    multifitlmby234(i, j) = 0;
                else
                    residuals = mdl0.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby234(i, j) = 0;
                        multifitlmby234_unnormal(i, j) = 1;
                        params246(:, i, j) = NaN;
                    else
                        params246(2, i, j) = table2array(mdl0.Coefficients(2, 1));
                        params246(3, i, j) = table2array(mdl0.Coefficients(3, 1));
                        params246(4, i, j) = table2array(mdl0.Coefficients(4, 1));
                    end
                end
            else
                tmp = table2array(mdl.Coefficients(2:4, 4));
                if sum(tmp < 0.05) < 3
                    multifitlmby234(i, j) = 0;
                else
                    residuals = mdl.Residuals.Raw;
                    [~, p_ks] = kstest(residuals);
                    if p_ks < 0.05
                        multifitlmby234(i, j) = 0;
                        multifitlmby234_unnormal(i, j) = 1;
                        params246(:, i, j) = NaN;
                    else
                        addsex234(i, j) = 1;
                        params246(2, i, j) = table2array(mdl.Coefficients(2, 1));
                        params246(3, i, j) = table2array(mdl.Coefficients(3, 1));
                        params246(4, i, j) = table2array(mdl.Coefficients(4, 1));
                        params246(5, i, j) = table2array(mdl.Coefficients(5, 1));
                    end
                end
            end
        end
    end
end

%% ----------------------------
%  9. 2-predictor subsets
%  ----------------------------
subset2 = {
    'multifitlmby12', [1 2], 1, 2;
    'multifitlmby13', [1 3], 1, 3;
    'multifitlmby14', [1 4], 1, 4;
    'multifitlmby23', [2 3], 2, 3;
    'multifitlmby24', [2 4], 2, 4;
    'multifitlmby34', [3 4], 3, 4;
};

for s = 1:size(subset2, 1)
    name = subset2{s, 1};
    idx  = subset2{s, 2};
    p1   = subset2{s, 3};
    p2   = subset2{s, 4};

    mask = zeros(size(sc, 1), size(sc, 2));
    addsex = zeros(size(sc, 1), size(sc, 2));

    for i = 2:size(sc, 1)
        for j = 1:i-1
            if (multifitlmby1234(i, j) + multifitlmby123(i, j) + ...
                multifitlmby124(i, j) + multifitlmby134(i, j) + multifitlmby234(i, j)) == 0
                X = eval(['[' variable_names{idx(1)} ', ' variable_names{idx(2)} ']']);
                mdl = fitlm(zscore([X, sex]), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
                tmp = table2array(mdl.Coefficients(2:3, 4));
                if sum(tmp < 0.05) == 2, mask(i, j) = 1; end
                mdl = fitlm(zscore(X), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
                tmp = table2array(mdl.Coefficients(2:3, 4));
                if sum(tmp < 0.05) == 2, mask(i, j) = 1; end
            end
        end
    end

    for i = 2:size(sc, 1)
        for j = 1:i-1
            if mask(i, j) == 1
                X = eval(['[' variable_names{idx(1)} ', ' variable_names{idx(2)} ']']);
                mdl0 = fitlm(zscore(X), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
                mdl  = fitlm(zscore([X, sex]), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
                if (table2array(mdl.Coefficients(4, 4)) > 0.05) && ...
                   (abs(mdl.Rsquared.Adjusted - mdl0.Rsquared.Adjusted) / mdl.Rsquared.Adjusted < 0.05 || ...
                    mdl.ModelCriterion.AIC > mdl0.ModelCriterion.AIC || ...
                    mdl.ModelCriterion.BIC > mdl0.ModelCriterion.BIC || ...
                    mdl.RMSE > mdl0.RMSE)
                    tmp = table2array(mdl0.Coefficients(2:3, 4));
                    if sum(tmp < 0.05) < 2
                        mask(i, j) = 0;
                    else
                        residuals = mdl0.Residuals.Raw;
                        [~, p_ks] = kstest(residuals);
                        if p_ks < 0.05
                            mask(i, j) = 0;
                            params246(:, i, j) = NaN;
                        else
                            params246(p1, i, j) = table2array(mdl0.Coefficients(2, 1));
                            params246(p2, i, j) = table2array(mdl0.Coefficients(3, 1));
                        end
                    end
                else
                    tmp = table2array(mdl.Coefficients(2:3, 4));
                    if sum(tmp < 0.05) < 2
                        mask(i, j) = 0;
                    else
                        residuals = mdl.Residuals.Raw;
                        [~, p_ks] = kstest(residuals);
                        if p_ks < 0.05
                            mask(i, j) = 0;
                            params246(:, i, j) = NaN;
                        else
                            addsex(i, j) = 1;
                            params246(p1, i, j) = table2array(mdl.Coefficients(2, 1));
                            params246(p2, i, j) = table2array(mdl.Coefficients(3, 1));
                            params246(5, i, j) = table2array(mdl.Coefficients(4, 1));
                        end
                    end
                end
            end
        end
    end

    eval([name ' = mask;']);
    eval([name '_unnormal = zeros(size(sc,1), size(sc,2));']);
    eval(['addsex' name(15:end) ' = addsex;']);
end

%% ----------------------------
%  10. 1-predictor subsets and sex-only
%  ----------------------------
subset1 = {
    'multifitlmby1', pubscore, 1;
    'multifitlmby2', priscore, 2;
    'multifitlmby3', rumscore, 3;
    'multifitlmby4', refscore, 4;
};

for s = 1:size(subset1, 1)
    name = subset1{s, 1};
    score = subset1{s, 2};
    pidx = subset1{s, 3};

    mask = zeros(size(sc, 1), size(sc, 2));
    addsex = zeros(size(sc, 1), size(sc, 2));

    for i = 2:size(sc, 1)
        for j = 1:i-1
            if (multifitlmby1234(i, j) + multifitlmby123(i, j) + ...
                multifitlmby124(i, j) + multifitlmby134(i, j) + ...
                multifitlmby234(i, j) + multifitlmby12(i, j) + ...
                multifitlmby13(i, j) + multifitlmby14(i, j) + ...
                multifitlmby23(i, j) + multifitlmby24(i, j) + ...
                multifitlmby34(i, j)) == 0
                mdl = fitlm(zscore([score, sex]), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
                tmp = table2array(mdl.Coefficients(2, 4));
                if sum(tmp < 0.05) == 1, mask(i, j) = 1; end
                mdl = fitlm(zscore(score), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
                tmp = table2array(mdl.Coefficients(2, 4));
                if sum(tmp < 0.05) == 1, mask(i, j) = 1; end
            end
        end
    end

    for i = 2:size(sc, 1)
        for j = 1:i-1
            if mask(i, j) == 1
                mdl0 = fitlm(zscore(score), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
                mdl  = fitlm(zscore([score, sex]), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
                if (table2array(mdl.Coefficients(3, 4)) > 0.05) && ...
                   (abs(mdl.Rsquared.Adjusted - mdl0.Rsquared.Adjusted) / mdl.Rsquared.Adjusted < 0.05 || ...
                    mdl.ModelCriterion.AIC > mdl0.ModelCriterion.AIC || ...
                    mdl.ModelCriterion.BIC > mdl0.ModelCriterion.BIC || ...
                    mdl.RMSE > mdl0.RMSE)
                    tmp = table2array(mdl0.Coefficients(2, 4));
                    if sum(tmp < 0.05) < 1
                        mask(i, j) = 0;
                    else
                        residuals = mdl0.Residuals.Raw;
                        [~, p_ks] = kstest(residuals);
                        if p_ks < 0.05
                            mask(i, j) = 0;
                            params246(:, i, j) = NaN;
                        else
                            params246(pidx, i, j) = table2array(mdl0.Coefficients(2, 1));
                        end
                    end
                else
                    tmp = table2array(mdl.Coefficients(2, 4));
                    if sum(tmp < 0.05) < 1
                        mask(i, j) = 0;
                    else
                        residuals = mdl.Residuals.Raw;
                        [~, p_ks] = kstest(residuals);
                        if p_ks < 0.05
                            mask(i, j) = 0;
                            params246(:, i, j) = NaN;
                        else
                            addsex(i, j) = 1;
                            params246(pidx, i, j) = table2array(mdl.Coefficients(2, 1));
                            params246(5, i, j) = table2array(mdl.Coefficients(3, 1));
                        end
                    end
                end
            end
        end
    end

    eval([name ' = mask;']);
    eval([name '_unnormal = zeros(size(sc,1), size(sc,2));']);
    eval(['addsex' name(15:end) ' = addsex;']);
end

% sex-only
multifitlmby1sex = zeros(size(sc, 1), size(sc, 2));
multifitlmby1sex_unnormal = zeros(size(sc, 1), size(sc, 2));
addsex1sex = zeros(size(sc, 1), size(sc, 2));

for i = 2:size(sc, 1)
    for j = 1:i-1
        if (multifitlmby1234(i, j) + multifitlmby123(i, j) + ...
            multifitlmby124(i, j) + multifitlmby134(i, j) + ...
            multifitlmby234(i, j) + multifitlmby12(i, j) + ...
            multifitlmby13(i, j) + multifitlmby14(i, j) + ...
            multifitlmby23(i, j) + multifitlmby24(i, j) + ...
            multifitlmby34(i, j)) == 0
            mdl = fitlm(zscore(sex), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            tmp = table2array(mdl.Coefficients(2, 4));
            if tmp < 0.05, multifitlmby1sex(i, j) = 1; end
        end
    end
end

for i = 2:size(sc, 1)
    for j = 1:i-1
        if multifitlmby1sex(i, j) == 1
            mdl = fitlm(zscore(sex), zscore(squeeze(sc(i, j, :))), 'RobustOpts', 'on');
            if table2array(mdl.Coefficients(2, 4)) < 0.05
                residuals = mdl.Residuals.Raw;
                [~, p_ks] = kstest(residuals);
                if p_ks < 0.05
                    multifitlmby1sex(i, j) = 0;
                    multifitlmby1sex_unnormal(i, j) = 1;
                end
            end
        end
    end
end

%% ----------------------------
%  11. Save
%  ----------------------------
save(fullfile(outDir, 'params246.mat'), 'params246');
save(fullfile(outDir, 'masks_1234.mat'), ...
     'multifitlmby1234', 'multifitlmby1234_unnormal', 'addsex1234');
save(fullfile(outDir, 'masks_123.mat'), ...
     'multifitlmby123', 'multifitlmby123_unnormal', 'addsex123');
save(fullfile(outDir, 'masks_124.mat'), ...
     'multifitlmby124', 'multifitlmby124_unnormal', 'addsex124');
save(fullfile(outDir, 'masks_134.mat'), ...
     'multifitlmby134', 'multifitlmby134_unnormal', 'addsex134');
save(fullfile(outDir, 'masks_234.mat'), ...
     'multifitlmby234', 'multifitlmby234_unnormal', 'addsex234');
save(fullfile(outDir, 'masks_2predictor.mat'), ...
     'multifitlmby12', 'multifitlmby13', 'multifitlmby14', ...
     'multifitlmby23', 'multifitlmby24', 'multifitlmby34');
save(fullfile(outDir, 'masks_1predictor.mat'), ...
     'multifitlmby1', 'multifitlmby2', 'multifitlmby3', 'multifitlmby4');
save(fullfile(outDir, 'masks_sex.mat'), ...
     'multifitlmby1sex', 'multifitlmby1sex_unnormal');