#!/bin/bash
# fMRI Preprocessing Pipeline
# Dependencies: FSL, AFNI

# Parameters
ATLAS_NAME='BrainnetomeAtlas'
TR=2.0          # Repetition time (seconds)
N_TR=330        # Number of time points to keep
FD_THR=0.3      # Frame displacement threshold (mm)
FWHM=5          # Smoothing kernel (mm)
LP=0.01         # High-pass filter (Hz)
HP=0.1          # Low-pass filter (Hz)

# Convert FWHM to sigma
sigma=$(echo "scale=10; $FWHM/2.3548" | bc)

# Process each subject
for sub in $(cat list.txt); do
    cd ${sub}
    
    # Step 1: Initial processing
    fslroi fmri.nii.gz fmri_drop10.nii.gz 10 ${N_TR}
    slicetimer -i fmri_drop10.nii.gz -o fmri_drop10.nii.gz -r ${TR}
    3dTstat -mean -prefix mean.nii.gz fmri_drop10.nii.gz
    mcflirt -in fmri_drop10.nii.gz -reffile mean.nii.gz -out mcf -plots
    
    # Step 2: Scrub volumes with high motion (MATLAB)
    matlab -nodisplay -r "scrub_fmri('${sub}', ${FD_THR}); exit"
    
    # Step 3: Extract covariates (WM, CSF, global)
    for mask in wm csf brainmask; do
        fslmaths mcf.nii.gz -mas ${mask}.nii.gz temp.nii.gz
        tt=$(fslstats temp.nii.gz -M)
        fslmaths ${mask}.nii.gz -bin -mul ${tt} temp2.nii.gz
        fslmaths temp.nii.gz -sub temp2.nii.gz temp3.nii.gz
        3dmaskave -mask ${mask}.nii.gz -quiet temp3.nii.gz > ${mask}.1D
    done
    
    # Step 4: Covariate regression
    paste wm.1D csf.1D mcf.par > covariates_raw.txt

    awk '{
         # Read all data into array
        for(i=1;i<=N_TR;i++) {
            data[N_TR,i]=$i
        }
    }
    END {
        # Calculate column means
        for(i=1;i<=8;i++) {
            sum=0
            for(j=1;j<=N_TR;j++) {
                sum+=data[j,i]
            }
            mean[i]=sum/N_TR
        }
        # Print demeaned values
        for(j=1;j<=N_TR;j++) {
            for(i=1;i<=8;i++) {
                printf "%f ", data[j,i]-mean[i]
            }
            printf "\n"
        }
    }' covariates_raw.txt > demeaned_covariates.txt

    fsl_glm -i mcf.nii.gz -d demeaned_covariates.txt --out_res=mcf_decovs.nii.gz
    
    # Step 5: Detrend
    3dTstat -mean -prefix mean.nii.gz mcf_decovs.nii.gz
    3dDetrend -polort 2 -prefix temp.nii.gz mcf_decovs.nii.gz
    fslmaths mean.nii.gz -add temp.nii.gz mcf_decovs_dt.nii.gz
    
    # Step 6: Spatial smoothing
    susan mcf_decovs_dt.nii.gz 100 ${sigma} 3 1 1 \
          brainmask.nii.gz 100 mcf_decovs_dt_susan.nii.gz
    fslmaths mcf_decovs_dt_susan.nii.gz -mas brainmask.nii.gz \
             mcf_decovs_dt_susan.nii.gz
    
    # Step 7: Bandpass filtering
    3dTproject -passband ${LP} ${HP} -polort 2 \
               -input mcf_decovs_dt_susan.nii.gz \
               -prefix mcf_decovs_dt_susan_filter.nii.gz
    fslmaths mcf_decovs_dt_susan_filter.nii.gz -mas brainmask.nii.gz \
             mcf_decovs_dt_susan_filter.nii.gz

    # Step 8: Compute functional connectivity matrix (MATLAB)
    matlab -nodisplay -r "compute_FC_matrix('${sub}', '${ATLAS_NAME}'); exit"
    
    # Cleanup intermediate files
    rm mcf_decovs.nii.gz mcf_decovs_dt.nii.gz mcf_decovs_dt_filter.nii.gz temp.nii.gz
    
    cd ..
done