---
preprint: true
title: Approximating full sample likelihoods from case-control rare variant summary statistics
authors:
 - Nikhil Milind*†
 - Huisheng Zhu*†
 - Jonathan K. Pritchard†
 - Jeffrey P. Spence†
journal: medRxiv
date: 2026-12-10
doi: 10.64898/2026.12.08.26369872
---

Rare variant burden tests for binary traits are a popular method for identifying disease-associated 
genes. Popular burden testing software packages use a score test to identify significant 
associations and report common summary statistics such as an estimated effect size and standard 
error. However, these summary statistics may bias downstream analyses such as meta-analysis, 
especially when the trait has a low prevalence. Here, we introduce an asymptotic profile 
log-likelihood (APLL), which provides a good estimate of the profile log-likelihood from the full 
sample using only summary statistics. This approach enables modeling flexibility beyond naive uses 
of the reported summary statistics, and performs much better than a commonly-used Gaussian 
approximation. We demonstrate the utility of the APLL for meta-analysis of gene-trait associations 
across cohorts, gene set enrichment analysis, and refinement of gene-level effect estimates using 
empirical Bayes. Our approach is available as an open-source package called *rare variant logistic 
regression from summaries* (rvlrs) and can be readily applied to publicly-available burden test 
summary statistics.
