# Forensic Research Provenance & Evidence Ledger

This document establishes the evidence classification model, cohort lineage records, historical discrepancy reconciliations, and cryptographic verification ledger governing all retained artifacts.

---

## 1. Evidence Model

To ensure transparency, artifacts and claims across this repository are categorized into three distinct evidentiary tiers:

### Canonical Current Protocol
Methods, source code implementations, and execution configurations that define the current manuscript's benchmark protocol. These represent the definitive, active operational procedures of the repository.

### Recovered Historical Evidence
Lightweight empirical data ledgers, parameter logs, and evaluation summaries recovered from past execution runs. These artifacts verify reported figures, tables, and claims even where large intermediate binary files are no longer tracked in Git.

### Unresolved Provenance
Procedures or decisions for which the empirical results survive but the original producer code, intermediate scripts, or formal algorithmic selection rules were not preserved in surviving project records.

---

## 2. Cohort Lineage & Disjoint Population Mapping

The lineage mapping connecting the initial ADHD-200 releases to the evaluated model populations is documented below:

```text
955 Available AAL-116 Connectivity Subjects
  │
  ├── 391 Aligned Clean Cohort (Exp 06)
  │     │   (Verified phenotypic and imaging quality control)
  │     ├── 162 Clean Prefix Partition (Exp 07 clean evaluation)
  │     │     ├── 103 Training Clean Subjects
  │     │     ├── 26 Validation Clean Subjects
  │     │     └── 33 Held-Out Test Clean Subjects
  │     └── 229 Residual Clean Subjects (positionally shifted to training pool)
  │
  └── 564 Unlabeled Candidate Subjects
        │   (Evaluated in Exp 06; Procedure II ensemble accepted 484 pseudo-labels)
        │
        └── 484 Genuine Pseudo-Labeled Subjects
              │
              └── Combined with 229 residual clean subjects:
                    └── 713 Training Expansion Pool (229 residual clean + 484 genuine pseudo)
                          │
                          └── Combined with 103 Clean Training:
                                ├── 816 Total Training Graphs (103 clean + 713 expansion pool)
                                └── 875 Accounted Exp 07 Population (816 train + 26 val + 33 test)
```

- **Proof of Subset Membership**: Analysis of subject identifiers confirms that all 162 clean Exp 07 subjects and all 229 residual expansion subjects exist within the 391 Exp 06 aligned cohort ([`results/exp07/clean_cohort_lineage.csv`](../results/exp07/clean_cohort_lineage.csv)).
- **Historical Positional Slicing**: The 713 subjects allocated to the Experiment 07 training expansion pool comprise 229 residual subjects from the original 391 clean-aligned cohort and 484 genuinely pseudo-labeled subjects from the Exp 06 Procedure II ensemble ($229 + 484 = 713$). Slicing placed indices $0\dots 161$ into the clean benchmark and indices $162\dots 874$ into the training expansion pool.
- **Historical Uncertainty**: The original rationale for selecting the specific 162-subject prefix rather than all 391 aligned subjects was not recorded in surviving project documentation.

---

## 3. Separation of Graph Construction Pipelines

Experiments 02 and 09 implement distinct graph pipelines that must not be conflated:

| Attribute | Experiment 02 Pipeline | Experiment 09 Pipeline |
| :--- | :--- | :--- |
| **Pipeline Type** | Dynamic sliding-window connectomics | Static population graph classification |
| **Parcellation** | Craddock-200 (190 ROIs) | Craddock-200 (190 ROIs) |
| **Algorithm** | Kruskal MST + Proportional Thresholding (MST+PT) | GNN: 90th-percentile signed upper-triangle normalized FC + self-loops; Classical: 90th-percentile nonzero $\|FC\|$ binary graph (no self-loops) |
| **Distance Metric** | $d_{ij} = 1 - |r_{ij}|$ | $r_{ij} \ge \text{percentile}(r, 90)$ |
| **Edge Density** | Exactly $\rho = 0.20$ ($E = 3,591$) | Mean $\rho = 0.10003$ |
| **Connectedness** | Guaranteed 1 connected component | Variable at the production top-10% threshold; recovered sweep reports mean 1.314 components and approximately 80.5% connected graphs ([`results/exp09/threshold_sweep_graph_statistics.csv`](../results/exp09/threshold_sweep_graph_statistics.csv)) |
| **Edge Attribute Semantics** | Retains signed $r_{ij}$ as `edge_attr` | Retains signed $r_{ij}$ as `edge_attr`; GCN consumes as `edge_weight`; GAT/SAGE/GIN use unweighted `edge_index` |

---

## 4. Historical Corrections & Reconciliations

Systematic code and execution audits identified and corrected several discrepancies between early working drafts and verified execution artifacts:

### Experiment 02: Distance Formulation
- *Historical Draft Claim*: $d_{ij} = \sqrt{2(1 - r_{ij})}$.
- *Audited Execution Reality*: Distance is defined as $d_{ij} = 1 - |r_{ij}|$ to accommodate positive and negative correlations while prioritizing strong absolute couplings for Kruskal's MST.

### Experiment 02 & 03: Signed Null Model and Production Realizations
- **Weight-Redistribution Null Model**: `src/exp02/signed_null_model.py` (`null_model_und_sign_fixed`) performs sign- and strength-constrained weight redistribution (`wei_freq = 0.1`) over the observed positive and negative binary adjacency masks. `src/exp02/signed_edge_rewiring.py` (`randmio_und_signed_fast`) is a standalone Numba-accelerated edge-rewiring benchmark module.
- **Production Null Count**: The production Exp 03 extraction pipeline (`PIPELINE_CONFIG` / `process_window()` in `notebooks/exp03/dynamic_graph_features_diagnosis_effects.ipynb`) computes `FINAL_N_NULLS = 10` null realizations per window across 31,060 windows.
- **Temporal Descriptor Tables**: `results/exp03/` stores the 11 canonical window/site summary descriptors (`dynamic_feature_statistics.csv`, `site_effect_anova.csv`) and the 764-subject summary (`subject_graph_feature_summary.csv`). `results/exp03/supplementary/exp03_temporal_descriptors_169.csv` records the complete 169 temporal-descriptor Welch $t$-test and BH-FDR table (169 unique descriptors, 23 BH-FDR-significant rows at $q < 0.05$) computed from `subject_temporal_features.parquet` using the protocol in `notebooks/exp05/dynamic_state_discovery.ipynb`: Cell 23 (`exec=113`, Welch $t$-test and Cohen's $d$), Cell 24 (`exec=114`, BH-FDR correction and `head(30)` output), and Cell 28 (`exec=117`, 13-descriptor aggregate breakdown).

### Experiment 04: Covariate Handling
- Exp 04 statistical models use `site`, `Age`, `Gender` (mode-imputed for 1 missing subject across 764 subjects), and binary diagnosis (`label_binary` / `DIAGNOSIS`). `Handedness` is retained in the subject metadata table only and does not enter ComBat or statistical models.

### Experiment 06 & 07: Cohort Inputs and Evaluation Artifacts
- `notebooks/exp06/semi_supervised_pseudolabeling.ipynb` contains exploratory atlas-extraction and semi-supervised workflows, while Exp 07 consumes the external `(875, 6670)` AAL-116 feature arrays (`X_combined_full.npy`, `y_combined.npy`, `subjects_combined.npy`).
- `src/exp07/quantum_models/qgcnn_training.py` writes training/validation history (`quantum_history.json`) and checkpoints; the archived 33-subject held-out test metrics are stored in `results/exp07/gcn_qgcnn_test_results.json`.
- **Exp 07 Graph & Training Contract**: `src/exp07/utils/graph_utils.py` zeroes matrix diagonals and stores no self-loops in `edge_index`; `src/exp07/utils/training_utils.py` uses unweighted `CrossEntropyLoss` and infers compute device from model parameters; both `gcn_training.py` and `qgcnn_training.py` use `ReduceLROnPlateau`.

### Experiment 08: Archived Exploratory Volumetric Analyses
- Exploratory volumetric analyses (3D CNN, NeuroSTORM, and temporal graph baselines) are archived in [`archive/exploratory_volumetric/`](../archive/exploratory_volumetric/) outside the present manuscript scope; Track C retains `Experiment 09` as its repository identifier.

### Experiment 09: Inputs, Graph Constructions, and Reporting Conventions
- **Inputs**: Exp 09 loads unharmonized normalized CC200 FC matrices (`X_fc_norm.npy`, 497 subjects, 7 sites) and 3 phenotypic features (`Age`, `Gender`, `Handedness`). Upstream representation-comparison summaries include both raw and ComBat-harmonized classical variants.
- **Two Graph Constructions**:
  1. Classical graph descriptors: unweighted binary graphs thresholded at the 90th percentile of nonzero `|X_fc_norm|` without self-loops.
  2. GNN population graphs: thresholded at the 90th percentile of signed upper-triangle `X_fc_norm` values with self-loops, 190-dim normalized FC node features (matrix diagonal retained in `build_pyg_data`), and stored signed `edge_attr` passed as `edge_weight` to GCN only (GAT, GraphSAGE, and GIN use unweighted `edge_index`).
- **Standard Deviation Convention**: `results/exp09/gnn_loso_summary_statistics.csv` reports sample SD (`ddof=1`), whereas `configs/exp09/gnn_configuration.json` records population SD (`ddof=0`) alongside `paper_reported_std_auc` (`ddof=1`).
- **Frozen Execution Records**: `notebooks/exp09/loso_classical_ml_baselines.ipynb` and `notebooks/exp09/loso_gnn_population_graphs.ipynb` are preserved as frozen historical execution records alongside the canonical tables in `results/exp09/` and the 35-row publication export in `results/exp09/supplementary/classical_ml_loso_matrix_35rows.csv`.

---

## 5. Threshold Provenance & Selection Status

The top-10% positive FC threshold in Experiment 09 represents a **recovered historical operating point**, not a reconstructable optimization result:
1. An exploratory 8-regime sweep (`none`, `top_5pct`, `top_10pct`, `top_15pct`, `top_20pct`, `abs_gt_0.2`, `abs_gt_0.25`, `abs_gt_0.3`) was recovered from execution artifacts ([`results/exp09/threshold_sweep_graph_statistics.csv`](../results/exp09/threshold_sweep_graph_statistics.csv)).
2. Downstream diagnostic validation confirmed superior performance for the positive threshold over absolute thresholding ([`results/exp09/threshold_positive_fc_diagnostic.csv`](../results/exp09/threshold_positive_fc_diagnostic.csv)).
3. The original producer script and exact historical selection rule were not preserved in surviving project records.
4. Consequently, this threshold is documented as a recovered empirical finding ([`configs/exp09/graph_threshold_selection.json`](../configs/exp09/graph_threshold_selection.json)).

---

## 6. Missing and Excluded Artifacts

The following artifacts cannot be redistributed or reconstructed from the public repository:
- **Raw Imaging Data**: Raw 4D BOLD NIfTI files (>120 GB) governed by ADHD-200 distribution terms.
- **Combined Training Arrays (Exp 07)**: `X_combined_full.npy`, `y_combined.npy`, `subjects_combined.npy` (875 subjects).
- **Deep Learning Checkpoints**: Checkpoint weights for Classical GCN and QGCNN (and archived NeuroSTORM).
- **Intermediate Feature Parquets (Exp 09)**: `w1_pheno_features.parquet`, `w1_graph_features.parquet`.

---

## 7. Retained Empirical Evidence Ledger

The canonical artifact manifest ([`results/manifest.csv`](../results/manifest.csv)) indexes all 41 retained canonical and supplementary results with exact SHA-256 cryptographic checksums:

| Retained Artifact | Originating Experiment | Dataset / Atlas | Sample Size ($N$) | Evidentiary Status | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`results/exp01/temporal_similarity_validation.csv`](../results/exp01/temporal_similarity_validation.csv) | EXP01 | CC200 | 764 | Derived | `5b626522f34c2a6ec29ed3f98e6a8f1d88cd70f2b013908b5134dcb41bcadf64` |
| [`results/exp01/static_dynamic_fc_comparison.csv`](../results/exp01/static_dynamic_fc_comparison.csv) | EXP01 | CC200 | 764 | Derived | `505e0ac4c9d100ea104a97caf0f0999a1475bb5c18eae0267ac46c9994f949c5` |
| [`results/exp02/graph_construction_configuration.csv`](../results/exp02/graph_construction_configuration.csv) | EXP02 | CC200 | 764 | Derived | `a1b4a16f94414246c7203060e88bb26500db97d1b59a32a21c394d5eed7c9ed7` |
| [`results/exp02/graph_metrics_window_level.csv`](../results/exp02/graph_metrics_window_level.csv) | EXP02 | CC200 | 764 | Derived | `d03a3ffc5b0a36a1720217678375fab0c35afb8af5960ca2b017196b94bb0275` |
| [`results/exp02/graph_metrics_subject_level.csv`](../results/exp02/graph_metrics_subject_level.csv) | EXP02 | CC200 | 764 | Derived | `644f63b8614cd01ba3c880466450041b8fe8ac7b5b2c18e96320212627b58da1` |
| [`results/exp02/graph_metrics_acquisition_level.csv`](../results/exp02/graph_metrics_acquisition_level.csv) | EXP02 | CC200 | 764 | Derived | `f30ae93f113f927a3a832a7dad524547f5389345ba7a49a3d8abc8d41c54daa2` |
| [`results/exp02/graph_metrics_site_level.csv`](../results/exp02/graph_metrics_site_level.csv) | EXP02 | CC200 | 764 | Derived | `2dd2efac3b09bc2508682e3ee8eea8ac35232325f255435a41e9732474ef2519` |
| [`results/exp03/dynamic_feature_statistics.csv`](../results/exp03/dynamic_feature_statistics.csv) | EXP03 | CC200 | 764 | Derived | `04d57c17e8618fc832582f3e164df9b4a391e82bf3be89c8d60359efdb91a674` |
| [`results/exp03/site_effect_anova.csv`](../results/exp03/site_effect_anova.csv) | EXP03 | CC200 | 764 | Derived | `29edeaf561d3643dbec39bccbd5df284d18af6ecec4e22ec41dfe26a1e47ee35` |
| [`results/exp03/subject_graph_feature_summary.csv`](../results/exp03/subject_graph_feature_summary.csv) | EXP03 | CC200 | 764 | Derived | `4ac20be39118594bbdaf4d6f388ca0589b83839ca6b6f258c2f6b0cdc7d6f375` |
| [`results/exp03/supplementary/exp03_temporal_descriptors_169.csv`](../results/exp03/supplementary/exp03_temporal_descriptors_169.csv) | EXP03 | CC200 | 764 | Derived | `319e49f2d2a8eee343ff73d768a94ec41ffa7c1d2f645d82f16d14bcf493baae` |
| [`results/exp04/combat_harmonization_comparison.csv`](../results/exp04/combat_harmonization_comparison.csv) | EXP04 | CC200 | 764 | Derived | `18da724e353968e7e9997a8abebf27121143d621a73eaeeae254f5d4e348fa5f` |
| [`results/exp04/site_prediction_combat_comparison.csv`](../results/exp04/site_prediction_combat_comparison.csv) | EXP04 | CC200 | 764 | Derived | `ceb3024ada226449f7c4b0327b0cd0c36bdee11f9f66de2f6db857511a9da37c` |
| [`results/exp04/diagnosis_prediction_combat_comparison.csv`](../results/exp04/diagnosis_prediction_combat_comparison.csv) | EXP04 | CC200 | 764 | Derived | `7445f7928ca9855728e9fe0f4cabc89d9c4dce2aa88ffe90989a0537ecc9a002` |
| [`results/exp04/graph_topology_preservation_combat.csv`](../results/exp04/graph_topology_preservation_combat.csv) | EXP04 | CC200 | 764 | Derived | `5b32bcd607227dbc774a6a171bd9fc3571ef1158601c99720dbafc8b4445ca5a` |
| [`results/exp04/site_effect_sizes_before_after_combat.csv`](../results/exp04/site_effect_sizes_before_after_combat.csv) | EXP04 | CC200 | 764 | Derived | `d16b69d4f975fb5ca652450d6495e8b1e42d69d22100ae73b2a1f9b3b5fcf30d` |
| [`results/exp05/dynamic_state_biomarkers.csv`](../results/exp05/dynamic_state_biomarkers.csv) | EXP05 | CC200 | 764 | Derived | `3f3523b67a3527b3a0305706e37bb54b727a1bf529930e3cd0bf1f27ebc2c087` |
| [`results/exp05/dynamic_state_sequences.csv`](../results/exp05/dynamic_state_sequences.csv) | EXP05 | CC200 | 764 | Derived | `973ae8486c92e397ccdc3bd94858f150825d0405f98cfcbc041460beb8f040e8` |
| [`results/exp05/dynamic_state_transitions.csv`](../results/exp05/dynamic_state_transitions.csv) | EXP05 | CC200 | 764 | Derived | `6404d322b0435f8c338f178f50e03818189d57f887e3fb0fce990995e28b72f4` |
| [`results/exp05/subject_dynamic_features.csv`](../results/exp05/subject_dynamic_features.csv) | EXP05 | CC200 | 764 | Derived | `356bf71bf4c37e1a38b4b7cde68d0fe8ff768e64f2213aeda579637b07689a4c` |
| [`results/exp05/subject_feature_correlations.csv`](../results/exp05/subject_feature_correlations.csv) | EXP05 | CC200 | 764 | Derived | `2aa57fa8692e17b1d9cb5a27eef6804116a80a823de1ea3280b4f22c7e5f92a5` |
| [`results/exp05/subject_feature_summary.csv`](../results/exp05/subject_feature_summary.csv) | EXP05 | CC200 | 764 | Derived | `2cb3187e0b4aa7d157e46f95c6c251a5ed4945bf3b5cdcc51490ffdf2739a120` |
| [`results/exp06/exp06_verified_results.json`](../results/exp06/exp06_verified_results.json) | EXP06 | AAL-116 | 955 | Reported | `df76c6c699f3c4dec6f4571f5b4af1a9b6d980982bf3dc07dd85787404aba31b` |
| [`results/exp07/gcn_qgcnn_test_results.json`](../results/exp07/gcn_qgcnn_test_results.json) | EXP07 | AAL-116 | 33 | Archived | `3e17b64c8ae666637ec2b53ff6b409970bb590fe6a818bce130f2f4e0c930ad9` |
| [`results/exp07/experiment_report.md`](../results/exp07/experiment_report.md) | EXP07 | AAL-116 | 33 | Archived | `b0faed59418fe12b73e82c40e1f3424b1df1fbcb358800e5f05f9afec35ca20e` |
| [`results/exp07/pseudolabel_provenance.json`](../results/exp07/pseudolabel_provenance.json) | EXP07 | AAL-116 | 875 | Reported | `e986669988ae8631b754e09ef86f6662e6ffdf4c6dbc565595429bed34a8038b` |
| [`results/exp07/clean_cohort_lineage.csv`](../results/exp07/clean_cohort_lineage.csv) | EXP07 | AAL-116 | 391 | Provenance | `e865a5754b8ea9c3e69467293648b47fd28b76875d026676c472e14bbfc2f254` |
| [`results/exp09/gnn_loso_fold_results.csv`](../results/exp09/gnn_loso_fold_results.csv) | EXP09 | CC200 | 497 | Derived | `539afa592b37dd42c1651e81bac2d8c17c667a13ff80f4ca3c1f5a34efe3ea0a` |
| [`results/exp09/classical_ml_canonical_results.csv`](../results/exp09/classical_ml_canonical_results.csv) | EXP09 | CC200 | 497 | Derived | `3b7fc43bfe42adffabb4a719787f24edca86d494620c7c7432e727131d021ec9` |
| [`results/exp09/classical_ml_historical_results.csv`](../results/exp09/classical_ml_historical_results.csv) | EXP09 | CC200 | 497 | Historical | `076e6ddd68b3e9c3a586565cb1b98b52fe10cd6805e4ce099854143ec656d4eb` |
| [`results/exp09/classical_ml_family_summary.csv`](../results/exp09/classical_ml_family_summary.csv) | EXP09 | CC200 | 497 | Derived | `4499271d4753184fa831832b1158b37cd45fe92f4be078f8d6403f81286966b6` |
| [`results/exp09/representation_pareto_analysis.csv`](../results/exp09/representation_pareto_analysis.csv) | EXP09 | CC200 | 497 | Derived | `b5d4200a003476415aac4c61ff01308b93aa6726030c33e7444f276e624ebcd2` |
| [`results/exp09/graph_preprocessing_summary.csv`](../results/exp09/graph_preprocessing_summary.csv) | EXP09 | CC200 | 497 | Derived | `2ab69569a22bba5603b0e6d329893ac75f18cd972623bda798d8e22481f9f8ea` |
| [`results/exp09/threshold_sweep_graph_statistics.csv`](../results/exp09/threshold_sweep_graph_statistics.csv) | EXP09 | CC200 | 497 | Historical | `cd0a714e43f4ce905268754b17a33d855bb316cc7a9b948b1dc7207180de0512` |
| [`results/exp09/threshold_positive_fc_diagnostic.csv`](../results/exp09/threshold_positive_fc_diagnostic.csv) | EXP09 | CC200 | 497 | Historical | `ae4b6153d370c1af73fc734e8e6a84c3afe5a485d852cf3e0668370a61510dc3` |
| [`results/exp09/threshold_absolute_fc_diagnostic.csv`](../results/exp09/threshold_absolute_fc_diagnostic.csv) | EXP09 | CC200 | 497 | Historical | `a024403690ef1dd198441d3e22dfce382f4071f7ebcbb7aca29320931d3be662` |
| [`results/exp09/gnn_loso_pairwise_tests.csv`](../results/exp09/gnn_loso_pairwise_tests.csv) | EXP09 | CC200 | 497 | Historical | `9dbe6cdd7aed848a253d2ecfca5963be926bb94d00ddd87273ff4f845240b532` |
| [`results/exp09/gnn_loso_summary_statistics.csv`](../results/exp09/gnn_loso_summary_statistics.csv) | EXP09 | CC200 | 497 | Historical | `7418c381bd946b8c36b52f4542d4df0f5c1b20539ed3706aae56eb7458167afe` |
| [`results/exp09/gnn_loso_error_analysis.csv`](../results/exp09/gnn_loso_error_analysis.csv) | EXP09 | CC200 | 497 | Historical | `7d87a833b1b146d876113f96713427dda9a907d860584d9f2d7d9566f0f91f2d` |
| [`results/exp09/exp09_verified_results.json`](../results/exp09/exp09_verified_results.json) | EXP09 | CC200 | 497 | Derived | `04919ab176839105a044ab44da3f46da87fc365fc1f37a49e85f7aa5ee6a0279` |
| [`results/exp09/supplementary/classical_ml_loso_matrix_35rows.csv`](../results/exp09/supplementary/classical_ml_loso_matrix_35rows.csv) | EXP09 | CC200 | 497 | Derived | `40a588e61e42f2a1175fb7a5236404f637917890eebd4c42206d02ceb238a2ec` |

---

## 8. Known Uncertainties

1. **Selection of 162 Exp 07 Subjects**: While mathematically verified as a strict prefix of the 391 aligned Exp 06 cohort, the scientific decision rule used to select the integer 162 was not recovered.
2. **Threshold Optimization Rule**: The selection of `top_10pct` in Exp 09 survives as an empirical data point supported by diagnostic sweeps, but the algorithmic optimization script is not retained.
3. **Hardware Platform for Initial Checkpoints**: The exact GPU hardware and driver versions used during the initial training of Exp 07 classical/quantum checkpoints were not formally recorded. Output paths in Exp 09 notebook cells indicate execution on a cloud instance (`/mnt/ADHD200`, `/home/nvidia/`), but specific hardware specifications are unknown.
