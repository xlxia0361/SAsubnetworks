function scrub_fmri(subj, FD_thr)
    % Load FD
    FD = load(fullfile(subj, 'FD.txt'));
    
    % Identify frames to scrub
    scrub = find(FD > FD_thr);
    scrub2 = [];
    for i = 1:length(scrub)
        scrub2 = [scrub2; scrub(i)-1; scrub(i); scrub(i)+1; scrub(i)+2];
    end
    scrub2 = unique(scrub2);
    scrub2(scrub2 < 1) = [];
    
    % Load NIfTI
    ni = load_untouch_nii(fullfile(subj, 'fmri190.nii.gz'));
    im = ni.img;
    scrub2(scrub2 > size(im,4)) = [];
    
    % Remove scrubbed frames
    im(:, :, :, scrub2) = [];
    ni.img = im;
    ni.hdr.dime.dim(5) = size(im,4);
    save_untouch_nii(ni, fullfile(subj, 'fmri_scrub.nii.gz'));
    
    % Rerun mcflirt
    system(sprintf('mcflirt -in fmri_scrub.nii.gz -reffile mean.nii.gz -out mcf -plots'));
    
    % Recompute FD
    mc = load(fullfile(subj, 'mcf.par'));
    radius = 50; % mm
    FD2 = zeros(size(mc,1)-1, 1);
    for t = 2:size(mc,1)
        diff = abs(mc(t,:) - mc(t-1,:));
        diff(1:3) = diff(1:3) * radius;
        FD2(t-1) = sum(diff);
    end
    dlmwrite(fullfile(subj, 'FD2.txt'), FD2, 'delimiter', '\n');
end