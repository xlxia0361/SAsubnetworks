%% ============================================================
%  Mindfulness training: longitudinal FC and network-level analyses
%
%  Inputs  (data/):
%    FC_MT_pre.mat, FC_MT_post.mat, FC_noMT_pre.mat, FC_noMT_post.mat
%      each: struct with field FC (246 x 246 x nSub)
%    practice_freq.txt           (nSub x 1)
%    behav_scores.mat            (14 raw scores + 4 factor scores)
%    params246.mat               (subnetwork weights)
%
%  Outputs (results/):
%    hub_nodes.mat
%    connection_level_results.mat
%    network_level_results.mat
%  ============================================================
clear; clc;

dataDir = 'data';
outDir  = 'results';
if ~exist(outDir, 'dir'), mkdir(outDir); end

%% ----------------------------
%  1. Load FC and hub nodes
%  ----------------------------
load(fullfile(dataDir, 'FC_MT_pre.mat'));   FC_MT_pre  = FC;
load(fullfile(dataDir, 'FC_MT_post.mat'));  FC_MT_post = FC;
load(fullfile(dataDir, 'FC_noMT_pre.mat')); FC_noMT_pre  = FC;
load(fullfile(dataDir, 'FC_noMT_post.mat'));FC_noMT_post = FC;

load(fullfile(dataDir, 'params246.mat'));   % 5 x 246 x 246
practice_freq = load(fullfile(dataDir, 'practice_freq.txt'));

% Top 15 hub regions per subnetwork (highest positive beta)
hubNodes = cell(4, 1);
for net = 1:4
    beta = squeeze(params246(net, :, :));
    beta = (beta + beta') / 2;
    nodal = sum(beta, 2);
    [~, idx] = sort(nodal, 'descend');
    hubNodes{net} = idx(1:15);
end
save(fullfile(outDir, 'hub_nodes.mat'), 'hubNodes');

%% ----------------------------
%  2. Extract FC among hub nodes
%  ----------------------------
netNames = {'PubS', 'PriS', 'SRum', 'SRef'};
FC_sub = struct();

for net = 1:4
    nodes = hubNodes{net};
    FC_sub.(netNames{net}).MT_pre   = FC_MT_pre(nodes, nodes, :);
    FC_sub.(netNames{net}).MT_post  = FC_MT_post(nodes, nodes, :);
    FC_sub.(netNames{net}).noMT_pre = FC_noMT_pre(nodes, nodes, :);
    FC_sub.(netNames{net}).noMT_post= FC_noMT_post(nodes, nodes, :);
end

%% ----------------------------
%  3. Connection-level analyses
%  ----------------------------
connResults = struct();

for net = 1:4
    name = netNames{net};
    nodes = hubNodes{net};
    nNode = numel(nodes);
    nConn = nNode * (nNode - 1) / 2;
    edgeIdx = nchoosek(1:nNode, 2);

    preMT   = squeeze(FC_sub.(name).MT_pre);
    postMT  = squeeze(FC_sub.(name).MT_post);
    preNoMT = squeeze(FC_sub.(name).noMT_pre);
    postNoMT= squeeze(FC_sub.(name).noMT_post);

    pMT = NaN(nConn, 1);
    pNoMT = NaN(nConn, 1);
    pPre = NaN(nConn, 1);
    pPost = NaN(nConn, 1);
    pFreq = NaN(nConn, 1);
    valid = false(nConn, 1);

    for c = 1:nConn
        i = edgeIdx(c, 1); j = edgeIdx(c, 2);

        vPreMT   = squeeze(preMT(i, j, :));
        vPostMT  = squeeze(postMT(i, j, :));
        vPreNoMT = squeeze(preNoMT(i, j, :));
        vPostNoMT= squeeze(postNoMT(i, j, :));

        % K-S normality (skip if too few unique values)
        if numel(unique(vPreMT)) > 10 && numel(unique(vPostMT)) > 10 && ...
           numel(unique(vPreNoMT)) > 10 && numel(unique(vPostNoMT)) > 10
            [~, k1] = kstest((vPreMT - mean(vPreMT)) / std(vPreMT));
            [~, k2] = kstest((vPostMT - mean(vPostMT)) / std(vPostMT));
            [~, k3] = kstest((vPreNoMT - mean(vPreNoMT)) / std(vPreNoMT));
            [~, k4] = kstest((vPostNoMT - mean(vPostNoMT)) / std(vPostNoMT));
            if min([k1 k2 k3 k4]) >= 0.05
                % baseline group difference
                [~, pPre] = ttest2(vPreMT, vPreNoMT);
                [~, pPost] = ttest2(vPostMT, vPostNoMT);
                if pPre(c) >= 0.05
                    [~, pMT(c)]   = ttest(vPreMT, vPostMT);
                    [~, pNoMT(c)] = ttest(vPreNoMT, vPostNoMT);

                    % frequency regression: post ~ freq + pre
                    T = table(vPostMT, practice_freq, vPreMT, ...
                              'VariableNames', {'post', 'freq', 'pre'});
                    mdl = fitlm(T, 'post ~ freq + pre', 'RobustOpts', 'on');
                    pFreq(c) = mdl.Coefficients.pValue(2);
                    valid(c) = true;
                end
            end
        end
    end

    % FDR within subnetwork
    qMT   = fdr_bh(pMT(valid));
    qNoMT = fdr_bh(pNoMT(valid));
    qPre  = fdr_bh(pPre(valid));
    qPost = fdr_bh(pPost(valid));
    qFreq = fdr_bh(pFreq(valid));

    connResults.(name).edgeIdx = edgeIdx;
    connResults.(name).pMT = pMT;
    connResults.(name).pNoMT = pNoMT;
    connResults.(name).pPre = pPre;
    connResults.(name).pPost = pPost;
    connResults.(name).pFreq = pFreq;
    connResults.(name).qMT = qMT;
    connResults.(name).qNoMT = qNoMT;
    connResults.(name).qPre = qPre;
    connResults.(name).qPost = qPost;
    connResults.(name).qFreq = qFreq;
    connResults.(name).valid = valid;
end
save(fullfile(outDir, 'connection_level_results.mat'), 'connResults');

%% ----------------------------
%  4. Network-level metrics
%  ----------------------------
netMetrics = struct();
metricNames = {'mFC', 'GE', 'MI', 'CC', 'CD'};

for net = 1:4
    name = netNames{net};
    nodes = hubNodes{net};
    for tp = {'MT_pre', 'MT_post', 'noMT_pre', 'noMT_post'}
        M = FC_sub.(name).(tp{1});
        M = M + permute(M, [2 1 3]);
        nSub = size(M, 3);
        vals = NaN(nSub, 5);

        for s = 1:nSub
            X = squeeze(M(:, :, s));
            X(isnan(X)) = 0;

            vals(s, 1) = mean(X(:));                   % mFC
            vals(s, 2) = efficiency_wei(X);            % GE
            vals(s, 3) = nanmean(matching_ind_und(X)(:)); % MI
            vals(s, 4) = mean(clustering_coef_wu(abs(X))); % CC
            Y = 1 - squareform(pdist(X, 'cosine'));
            vals(s, 5) = nanmean(Y(:));                % CD
        end
        netMetrics.(name).(tp{1}) = vals;
    end
end

% Paired / two-sample tests + FDR
netStats = struct();
for net = 1:4
    name = netNames{net};
    for m = 1:5
        preMT  = netMetrics.(name).MT_pre(:, m);
        postMT = netMetrics.(name).MT_post(:, m);
        preNo  = netMetrics.(name).noMT_pre(:, m);
        postNo = netMetrics.(name).noMT_post(:, m);

        [~, pMT]   = ttest(preMT, postMT);
        [~, pNoMT] = ttest(preNo, postNo);
        [~, pPre]  = ttest2(preMT, preNo);
        [~, pPost] = ttest2(postMT, postNo);

        netStats.(name).(metricNames{m}) = ...
            [pMT, pNoMT, pPre, pPost];
    end
end

% Frequency regression: post ~ freq + pre
freqStats = struct();
for net = 1:4
    name = netNames{net};
    for m = 1:5
        post = netMetrics.(name).MT_post(:, m);
        pre  = netMetrics.(name).MT_pre(:, m);
        T = table(post, practice_freq, pre, ...
                  'VariableNames', {'post', 'freq', 'pre'});
        mdl = fitlm(T, 'post ~ freq + pre', 'RobustOpts', 'on');
        freqStats.(name).(metricNames{m}) = ...
            struct('p', mdl.Coefficients.pValue(2), ...
                   'beta', mdl.Coefficients.Estimate(2));
    end
end

%% ----------------------------
%  5. Network metrics vs behavioural scores/factors
%  ----------------------------
behav = load(fullfile(dataDir, 'behav_scores.mat')); % raw 14 + 4 factors
rawScores    = behav.rawScores;
factorScores = behav.factorScores;

behavStats = struct();
for net = 1:4
    name = netNames{net};
    post = netMetrics.(name).MT_post;
    pre  = netMetrics.(name).MT_pre;
    for m = 1:5
        for b = 1:size(rawScores, 2)
            y = post(:, m);
            x = rawScores(:, b);
            T = table(y, x, pre(:, m), ...
                      'VariableNames', {'post', 'score', 'pre'});
            mdl = fitlm(T, 'post ~ score + pre', 'RobustOpts', 'on');
            behavStats.(name).raw(m, b).p = mdl.Coefficients.pValue(2);
        end
        for f = 1:size(factorScores, 2)
            y = post(:, m);
            x = factorScores(:, f);
            T = table(y, x, pre(:, m), ...
                      'VariableNames', {'post', 'score', 'pre'});
            mdl = fitlm(T, 'post ~ score + pre', 'RobustOpts', 'on');
            behavStats.(name).factor(m, f).p = mdl.Coefficients.pValue(2);
        end
    end
end

%% ----------------------------
%  6. LOOCV prediction for surviving associations
%  ----------------------------
loocvResults = struct();
for net = 1:4
    name = netNames{net};
    post = netMetrics.(name).MT_post;
    pre  = netMetrics.(name).MT_pre;
    for m = 1:5
        for b = 1:size(rawScores, 2)
            if behavStats.(name).raw(m, b).p < 0.05
                y = post(:, m);
                x = rawScores(:, b);
                p = pre(:, m);
                [r, pval] = loocv_linear(x, y, p);
                loocvResults.(name).raw(m, b) = ...
                    struct('r', r, 'p', pval);
            end
        end
    end
end

save(fullfile(outDir, 'network_level_results.mat'), ...
     'netMetrics', 'netStats', 'freqStats', 'behavStats', 'loocvResults');

fprintf('All mindfulness analyses completed.\n');

%% ----------------------------
%  Helper functions
%  ----------------------------
function q = fdr_bh(p)
    p = p(:);
    m = numel(p);
    [~, idx] = sort(p);
    q = NaN(size(p));
    q_sorted = p(idx) .* m ./ (1:m)';
    q_sorted = min(q_sorted, 1);
    for i = m-1:-1:1
        q_sorted(i) = min(q_sorted(i), q_sorted(i+1));
    end
    q(idx) = q_sorted;
end

function [r, pval] = loocv_linear(x, y, cov)
    n = numel(y);
    yhat = NaN(n, 1);
    for i = 1:n
        train = true(n, 1); train(i) = false;
        T = table(y(train), x(train), cov(train), ...
                  'VariableNames', {'y', 'x', 'cov'});
        mdl = fitlm(T, 'y ~ x + cov', 'RobustOpts', 'on');
        yhat(i) = predict(mdl, table(y(i), x(i), cov(i), ...
                          'VariableNames', {'y', 'x', 'cov'}));
    end
    [r, pval] = corr(y, yhat, 'Type', 'Pearson');
end