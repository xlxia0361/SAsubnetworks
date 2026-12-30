# Self-awareness subnetworks: structure, psychiatric dysregulation, and mindfulness plasticity
This repository contains the analysis code for the manuscript:

**A four-dimensional neural architecture of self-awareness with dissociable psychiatric vulnerabilities and mindfulness plasticity**
The code covers:
1. Construction of four self-awareness structural subnetworks (PubS, PriS, SRum, SRef) from whole-brain structural connectivity (SC).
2. Multiscale validation: construct validity, behavioural predictive validity, and transcriptional signatures.
3. HC vs. MDD / HC vs. SZ comparison at connection and network levels.
4. Longitudinal mindfulness training (MT) analyses: connection-level FC changes, frequency-related associations, and network-level metrics/behavioural predictions.

## Requirements
- MATLAB R2020b or later (Statistics and Machine Learning Toolbox).
- FSL (for PROBTRACKX2, BEDPOSTX2, eddy; preprocessing).
- SPM12 / `load_untouch_nii`, `save_untouch_nii` for NIfTI I/O.
- Brain Connectivity Toolbox (BCT) for `efficiency_wei`, `matching_ind_und`, `clustering_coef_wu`.
- DAVID (web) for GO/KEGG enrichment (not run in MATLAB).

## Data availability
The neuroimaging and behavioural data are not publicly available owing to participant privacy and ethical restrictions, but are available from the corresponding author on reasonable request.
Public datasets used:
- Allen Human Brain Atlas (AHBA): https://human.brain-map.org/static/download
- Brainnetome Atlas: https://atlas.brainnetome.org/

## Citation
If you use this code, please cite the manuscript
