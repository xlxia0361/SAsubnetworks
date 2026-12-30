#!/bin/bash

# 1. Copy and rename input files (assume standard naming)
cp ${RAWDIR}/dwi.nii.gz ${OUTDIR}/data.nii.gz
cp ${RAWDIR}/dwi.bvec ${OUTDIR}/bvecs
cp ${RAWDIR}/dwi.bval ${OUTDIR}/bvals

# 2. Extract first b0 volume for brain extraction
fslroi ${OUTDIR}/data.nii.gz ${OUTDIR}/b0 0 1
bet ${OUTDIR}/b0 ${OUTDIR}/b0_brain -f 0.3 -m

# 3. Eddy current and motion correction (FSL eddy)
# Prepare index file (all 1's, one per volume)
nvols=$(fslval ${OUTDIR}/data.nii.gz dim4)
indx=$(for ((i=1; i<=${nvols}; i++)); do echo -n "1 "; done)
echo $indx > ${OUTDIR}/index.txt

# acqp file (phase encoding parameters - adjust for your data)
echo "0 1 0 0.05" > ${OUTDIR}/acqp.txt

# Run eddy
eddy --imain=${OUTDIR}/data.nii.gz \
     --mask=${OUTDIR}/b0_brain_mask.nii.gz \
     --acqp=${OUTDIR}/acqp.txt \
     --index=${OUTDIR}/index.txt \
     --bvecs=${OUTDIR}/bvecs \
     --bvals=${OUTDIR}/bvals \
     --out=${OUTDIR}/eddy_corrected

# 4. Create final brain mask from corrected data
fslroi ${OUTDIR}/eddy_corrected.nii.gz ${OUTDIR}/b0_corrected 0 1
bet ${OUTDIR}/b0_corrected ${OUTDIR}/dwi_brain -f 0.3 -m

# 5. Run BEDPOSTX (Bayesian Estimation of Diffusion Parameters)
cd ${OUTDIR}
bedpostx ${OUTDIR} -n 2

# 6. Run PROBTRACKX2 (probabilistic tractography from seed regions)
probtrackx2 -x BrainnetomeAtlas_in_DWI.nii.gz \
            --network \
            -l --onewaycondition -c 0.2 -S 2000 \
            --steplength=0.5 -P 5000 --fibthresh=0.01 \
            --distthresh=0.0 --sampvox=0.0 \
            --forcedir --opd \
            -s ${OUTDIR}.bedpostx \
            -m ${OUTDIR}/dwi_brain_mask.nii.gz \
            --dir=${OUTDIR}/network_matrix