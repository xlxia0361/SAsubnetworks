%% ============================================================
%  Transcriptional signatures of self-awareness subnetworks
%
%  Inputs  (data/):
%    BN_Atlas_246_2mm.nii.gz
%    AHBA/                     (6 donors; each with
%      SampleAnnot.csv, MicroarrayExpression.csv, PACall.csv, Probes.csv)
%    AHBA/list.txt
%    params246.mat             (from subnetwork construction)
%
%  Outputs (results/):
%    gene_BA_expression_matrix.xlsx (per donor)
%    Region_*_top_genes.xlsx
%    cleaned_Region_*_top_genes.xlsx
%    subnetwork_gene_sets.mat
%  ============================================================
clear; clc;

dataDir  = 'data';
ahbaDir  = fullfile(dataDir, 'AHBA');
outDir   = 'results';
roiDir   = fullfile(outDir, 'ROIgenes');
if ~exist(outDir, 'dir'), mkdir(outDir); end
if ~exist(roiDir, 'dir'),  mkdir(roiDir);  end

%% ----------------------------
%  1. Brainnetome atlas
%  ----------------------------
V = spm_vol(fullfile(dataDir, 'BN_Atlas_246_2mm.nii.gz'));
brainnetome_vol = spm_read_vols(V);

%% ----------------------------
%  2. Per-donor expression matrix -> brain regions
%  ----------------------------
subs = textread(fullfile(ahbaDir, 'list.txt'), '%s');
for subn = 1:length(subs)
    sub = subs{subn};
    subDir = fullfile(ahbaDir, sub);

    sampleTable = readtable(fullfile(subDir, 'SampleAnnot.csv'));
    mni_coords  = sampleTable{:, {'mni_x', 'mni_y', 'mni_z'}};
    numSamples  = size(mni_coords, 1);

    region_labels = zeros(numSamples, 1);
    for i = 1:numSamples
        x = round((mni_coords(i,1) - V.mat(1,4)) / V.mat(1,1)) + 1;
        y = round((mni_coords(i,2) - V.mat(2,4)) / V.mat(2,2)) + 1;
        z = round((mni_coords(i,3) - V.mat(3,4)) / V.mat(3,3)) + 1;
        if x > 0 && x <= size(brainnetome_vol, 1) && ...
           y > 0 && y <= size(brainnetome_vol, 2) && ...
           z > 0 && z <= size(brainnetome_vol, 3)
            region_labels(i) = brainnetome_vol(x, y, z);
        else
            region_labels(i) = 0;
        end
    end

    ExpData   = readtable(fullfile(subDir, 'MicroarrayExpression.csv'));
    probe_ids = ExpData{:, 1};
    ExpMatrix = table2array(ExpData(:, 2:end));

    PACall      = readtable(fullfile(subDir, 'PACall.csv'));
    PACallMatrix = table2array(PACall(:, 2:end));

    Probes       = readtable(fullfile(subDir, 'Probes.csv'));
    gene_symbols = Probes.gene_symbol;

    % Filter low-quality probes: present in >= 50% samples
    threshold_ratio = 0.5;
    min_p_samples   = size(PACallMatrix, 2) * threshold_ratio;
    is_valid_probe  = sum(PACallMatrix == 1, 2) >= min_p_samples;

    ExpMatrix_filtered    = ExpMatrix(is_valid_probe, :);
    probe_ids_filtered    = probe_ids(is_valid_probe);
    gene_symbols_filtered = gene_symbols(is_valid_probe);

    % Collapse multiple probes per gene by median
    [unique_genes, ~, gene_idx] = unique(gene_symbols_filtered);
    numGenes   = length(unique_genes);
    numSamples = size(ExpMatrix_filtered, 2);
    GeneExpMatrix = zeros(numGenes, numSamples);

    for i = 1:numGenes
        probe_indices = (gene_idx == i);
        if sum(probe_indices) == 1
            GeneExpMatrix(i, :) = ExpMatrix_filtered(probe_indices, :);
        else
            GeneExpMatrix(i, :) = median(ExpMatrix_filtered(probe_indices, :), 1);
        end
    end

    % Map samples to Brainnetome regions; median across samples
    brain_regions = unique(region_labels(region_labels ~= 0));
    numRegions    = length(brain_regions);
    FinalExpression = zeros(numGenes, numRegions);

    for i = 1:numRegions
        current_region = brain_regions(i);
        sample_indices = find(region_labels == current_region);
        if ~isempty(sample_indices)
            region_exp_data = GeneExpMatrix(:, sample_indices);
            FinalExpression(:, i) = median(region_exp_data, 2, 'omitnan');
        else
            FinalExpression(:, i) = NaN;
        end
    end

    ResultTable = array2table(FinalExpression);
    ResultTable.Properties.RowNames = unique_genes;
    ResultTable.Properties.VariableNames = compose('Region%d', brain_regions);
    writetable(ResultTable, fullfile(subDir, 'gene_BA_expression_matrix.xlsx'), ...
               'WriteRowNames', true);
    fprintf('Saved expression matrix: %s\n', sub);
end

%% ----------------------------
%  3. Subnetwork core ROIs (top 15 hubs)
%  ----------------------------
load(fullfile(outDir, 'params246.mat'));  % params246
bnatlas = brainnetome_vol;

% ROI lists in LRLRLR indexing; convert to LLLRRR for atlas overlay
% (kept as explicit lists for reproducibility)
pubROI = [11,13,39,43,51,57,71,127,30,46,54,64,110,128,140];
priROI = [15,175,217,237,20,40,50,58,68,84,136,140,188,204,212];
rumROI = [87,89,117,155,181,219,223,6,8,10,184,216,228,236,240];
refROI = [3,13,15,17,45,75,117,119,143,147,167,171,197,229,168];

roiSets = struct('pub', pubROI, 'pri', priROI, 'rum', rumROI, 'ref', refROI);
roiNames = fieldnames(roiSets);

% Save ROI NIfTI masks
for r = 1:numel(roiNames)
    name = roiNames{r};
    roiList = roiSets.(name);
    im2 = zeros(size(bnatlas));
    for i = 1:size(bnatlas, 1)
        for j = 1:size(bnatlas, 2)
            for k = 1:size(bnatlas, 3)
                if ismember(bnatlas(i,j,k), roiList)
                    im2(i,j,k) = bnatlas(i,j,k);
                end
            end
        end
    end
    info = load_untouch_nii(fullfile(dataDir, 'BN_Atlas_246_2mm.nii.gz'));
    info.img = im2;
    save_untouch_nii(info, fullfile(outDir, [name 'ROI_n15.nii.gz']));
end

%% ----------------------------
%  4. High-expression genes per ROI, consensus across donors
%  ----------------------------
subjects = textread(fullfile(ahbaDir, 'list.txt'), '%s');
target_regions = unique([pubROI, priROI, rumROI, refROI]);
top_percent = 0.05;
min_subjects_agree = 3;
num_subjects = length(subjects);
num_regions  = length(target_regions);

subjects_results = cell(num_subjects, num_regions);

for s = 1:num_subjects
    sub_name = subjects{s};
    file_path = fullfile(ahbaDir, sub_name, 'gene_BA_expression_matrix.xlsx');
    if ~exist(file_path, 'file')
        warning('Missing file: %s', file_path);
        continue;
    end

    data_table = readtable(file_path);
    gene_names = data_table.Row;
    expression_matrix = table2array(data_table(:, 2:end));
    col_names = data_table.Properties.VariableNames;
    region_ids = str2double(extractAfter(col_names(2:end), 'Region'));

    for r = 1:num_regions
        target_region = target_regions(r);
        region_idx = find(region_ids == target_region);
        if isempty(region_idx)
            continue;
        end
        expr_values = expression_matrix(:, region_idx);
        valid_idx   = ~isnan(expr_values);
        valid_genes = gene_names(valid_idx);
        valid_expr  = expr_values(valid_idx);

        [sorted_expr, sort_idx] = sort(valid_expr, 'descend');
        sorted_genes = valid_genes(sort_idx);

        top_n    = max(1, round(length(sorted_genes) * top_percent));
        top_genes = sorted_genes(1:top_n);
        top_values = sorted_expr(1:top_n);

        gene_expr_map = containers.Map();
        for g = 1:length(top_genes)
            gene_expr_map(top_genes{g}) = top_values(g);
        end

        subjects_results{s, r}.subject = sub_name;
        subjects_results{s, r}.region  = target_region;
        subjects_results{s, r}.top_genes = top_genes;
        subjects_results{s, r}.top_values = top_values;
        subjects_results{s, r}.gene_expression_map = gene_expr_map;
    end
end

consensus_results = cell(num_regions, 1);
for r = 1:num_regions
    target_region = target_regions(r);
    all_top_genes = {};
    subject_gene_expr = cell(num_subjects, 1);

    for s = 1:num_subjects
        if ~isempty(subjects_results{s, r}) && isfield(subjects_results{s, r}, 'top_genes')
            current_genes = subjects_results{s, r}.top_genes;
            all_top_genes = [all_top_genes; current_genes];
            subject_gene_expr{s} = subjects_results{s, r}.gene_expression_map;
        else
            subject_gene_expr{s} = containers.Map();
        end
    end

    if isempty(all_top_genes), continue; end

    [unique_genes, ~, gene_idx] = unique(all_top_genes);
    gene_counts = accumarray(gene_idx, 1);

    consensus_mask   = gene_counts >= min_subjects_agree;
    consensus_genes  = unique_genes(consensus_mask);
    consensus_counts = gene_counts(consensus_mask);

    [~, sort_order] = sort(consensus_counts, 'descend');
    consensus_genes_sorted  = consensus_genes(sort_order);
    consensus_counts_sorted = consensus_counts(sort_order);

    num_consensus = length(consensus_genes_sorted);
    subject_expr_matrix = NaN(num_consensus, num_subjects);
    for i = 1:num_consensus
        gene = consensus_genes_sorted{i};
        for s = 1:num_subjects
            if subject_gene_expr{s}.isKey(gene)
                subject_expr_matrix(i, s) = subject_gene_expr{s}(gene);
            end
        end
    end

    consensus_results{r}.region = target_region;
    consensus_results{r}.consensus_genes  = consensus_genes_sorted;
    consensus_results{r}.consensus_counts = consensus_counts_sorted;
    consensus_results{r}.subject_expressions = subject_expr_matrix;
    consensus_results{r}.total_subjects = num_subjects;
    consensus_results{r}.threshold = min_subjects_agree;
end

%% ----------------------------
%  5. Export consensus gene tables
%  ----------------------------
genenames = readtable(fullfile(ahbaDir, 'donor12876', 'Probes.csv'));
genenamesdata = table2array(genenames(:, 4:5));

for r = 1:num_regions
    if isempty(consensus_results{r}) || ...
       ~isfield(consensus_results{r}, 'consensus_genes'), continue; end
    region = consensus_results{r}.region;
    consensus_genes = consensus_results{r}.consensus_genes;
    consensus_counts = consensus_results{r}.consensus_counts;
    subject_expr_matrix = consensus_results{r}.subject_expressions;

    if isempty(consensus_genes), continue; end

    var_names = [{'Gene_symbol', 'NumSubjects', 'Gene_name'}, subjects(:)'];
    num_genes = length(consensus_genes);
    table_data = cell(num_genes, 2 + num_subjects);

    for i = 1:num_genes
        table_data{i, 1} = ['''' consensus_genes{i}];
        table_data{i, 2} = consensus_counts(i);
        idx = find(contains(genenames.gene_symbol, consensus_genes{i}));
        if ~isempty(idx)
            tmp = genenamesdata(idx(1), :);
            table_data{i, 3} = tmp{2};
        end
        for s = 1:num_subjects
            if ~isnan(subject_expr_matrix(i, s))
                table_data{i, 3 + s} = subject_expr_matrix(i, s);
            else
                table_data{i, 3 + s} = NaN;
            end
        end
    end

    T_consensus = cell2table(table_data, 'VariableNames', var_names);
    output_file = fullfile(roiDir, sprintf('Region_%d_top_genes.xlsx', region));
    writetable(T_consensus, output_file);
end

%% ----------------------------
%  6. Remove non-RefSeq gene names
%  ----------------------------
files = dir(fullfile(roiDir, 'Region_*_top_genes.xlsx'));
for k = 1:numel(files)
    fname = files(k).name;
    T = readtable(fullfile(roiDir, fname));
    colC = T{:, 3};
    mask = contains(colC, 'non-RefSeq');
    T(mask, :) = [];
    writetable(T, fullfile(roiDir, ['cleaned_' fname]));
end

%% ----------------------------
%  7. Build subnetwork-specific gene sets
%  ----------------------------
threshold_map = [0, 0.02, 0.04, 0.06, 0.08, 0.10];
symptom_names   = {'pubROI_syms', 'priROI_syms', 'rumROI_syms', 'refROI_syms'};
symptom_targets = {pubROI, priROI, rumROI, refROI};
symptom_sets = struct();

for s = 1:length(symptom_names)
    sym_name = symptom_names{s};
    targets  = symptom_targets{s};
    selected_all = {};

    for region_id = targets
        file_name = fullfile(roiDir, sprintf('cleaned_Region_%d_top_genes.xlsx', region_id));
        if ~exist(file_name, 'file'), continue; end

        T = readtable(file_name);
        if size(T, 2) < 2, continue; end

        gene_names   = T{:, 1};
        coexp_counts = T{:, 2};
        unique_counts = unique(coexp_counts);

        if max(unique_counts) == 6
            idx = 1:round(length(gene_names) * threshold_map(6));
        elseif max(unique_counts) == 5
            idx = 1:round(length(gene_names) * threshold_map(5));
        elseif max(unique_counts) == 4
            idx = 1:round(length(gene_names) * threshold_map(4));
        elseif max(unique_counts) == 3
            idx = 1:round(length(gene_names) * threshold_map(3));
        elseif max(unique_counts) == 2
            idx = 1:round(length(gene_names) * threshold_map(2));
        else
            idx = [];
        end
        selected_all = [selected_all; gene_names(idx)];
    end

    symptom_sets.(strrep(sym_name, 'ROI_syms', '')) = unique(selected_all);
end

save(fullfile(outDir, 'subnetwork_gene_sets.mat'), '-struct', 'symptom_sets');
fprintf('Done. Saved subnetwork gene sets.\n');