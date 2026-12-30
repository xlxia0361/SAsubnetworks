function compute_FC_matrix(subj, atlas_name)
% Compute ROI-based functional connectivity matrix
%
% Input:
%   subj        - subject directory (string)
%   atlas_name  - atlas filename (e.g., 'BNatlas.nii.gz')

    fprintf('Computing FC matrix for %s\n', subj);
    
    % Load atlas (Brainnetome)
    ni_atlas = load_untouch_nii(fullfile(subj, atlas_name));
    roi = ni_atlas.img;
    n_roi = max(roi(:));
    fprintf('  Atlas has %d ROIs\n', n_roi);
    
    % Load preprocessed fMRI data
    ni_fmri = load_untouch_nii(fullfile(subj, 'mcf_decovs_dt_filter_susan.nii.gz'));
    im = ni_fmri.img;
    n_T = size(im, 4);
    fprintf('  fMRI data: %d x %d x %d x %d\n', size(im,1), size(im,2), size(im,3), n_T);
    
    % Initialize FC matrix
    FC = nan(n_roi, n_roi);
    
    % Compute time series for each ROI
    roi_ts = zeros(n_T, n_roi);
    for r = 1:n_roi
        mask = (roi == r);
        if sum(mask(:)) > 0
            % Average time series within ROI
            roi_ts(:, r) = squeeze(mean(mean(mean(im .* mask, 1), 2), 3));
        end
    end
    
    % Compute correlation matrix
    fprintf('  Computing pairwise correlations...\n');
    for i = 2:n_roi
        for j = 1:i-1
            % Skip if either ROI has no voxels
            if sum(roi(:)==i)==0 || sum(roi(:)==j)==0
                continue;
            end
            rho = corr(roi_ts(:, i), roi_ts(:, j));
            FC(i, j) = rho;
            FC(j, i) = rho;
        end
    end
    
    % Set diagonal to 1
    for i = 1:n_roi
        FC(i, i) = 1;
    end
    
    % Save
    save_path = fullfile(subj, 'FC.mat');
    save(save_path, 'FC');
    fprintf('  FC matrix saved to: %s\n', save_path);
    
    fprintf('FC computation completed for %s\n', subj);
end