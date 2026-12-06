# Final-Year Project Report & Presentation Outline

## 16-Section Report Outline
1. **Abstract**: Summary of Android malware detection, privacy risks of static feature sharing, importance-guided LDP allocation, and key experimental findings.
2. **Problem Statement**: Balancing malware detection utility against user/app privacy when transmitting static APK features to a central detection server.
3. **Existing System**: Centralized malware detectors (no privacy) and uniform LDP approaches (waste privacy budget on low-importance features).
4. **Proposed System**: Importance-guided privacy budget allocation using validation-set permutation importance + Binary Randomized Response + LDP-trained classifiers.
5. **Literature Review & Research Gap**: Drebin (Arp et al., 2014), Drebin-215 (Yerima, 2018), Local Differential Privacy (Duchi et al.; Erlingsson et al. RAPPOR), and the gap in feature-importance-aware LDP for malware detection.
6. **System Architecture**: Local trusted client (Androguard static extraction + LDP randomization) vs. untrusted central server (FastAPI + LDP-trained Random Forest + SQLite metadata store).
7. **Dataset Description**: Drebin-215 (`15,036` raw records: `5,560` malware, `9,476` benign, `215` binary features), deduplication, and top-40 feature selection.
8. **Methodology & Mathematical Formulas**: Permutation importance, constrained simplex-projected budget allocation ($\sum \epsilon_i = \epsilon_{\text{total}}$), and Binary Randomized Response ($P(\text{keep}) = \frac{e^{\epsilon_i}}{1+e^{\epsilon_i}}$).
9. **Privacy Threat Model & Guarantee**: Honest-but-curious central server; per-application $\epsilon_{\text{total}}$-LDP under basic sequential composition; distinction between local and central DP.
10. **Implementation Details**: Python 3.11, Scikit-learn, Androguard, FastAPI, SQLite, React, Recharts.
11. **Experimental Setup**: Stratified 60/20/20 split, zero test leakage, $\epsilon \in \{1, 2, 4, 8, 16\}$, 3 strategies, 3 classifiers, 3 random seeds.
12. **Results & Discussion**: Comparison tables and $\epsilon$ vs. F1/PR-AUC curves from `results/experiment_results.json`.
13. **Limitations**: Drebin-215 CSV lacks family/author IDs for group splitting; static analysis only; repeated queries consume additional privacy budget.
14. **Future Enhancements**: On-device WebAssembly/Android client extraction, Rényi DP composition, and concept-drift adaptation.
15. **Conclusion**: Summary of utility preservation under importance-guided LDP.
16. **References**: Arp et al. (2014), Yerima (2018), Dwork & Roth (2014), Erlingsson et al. (2014).

## Presentation Outline (10–12 Slides)
1. Title & Team
2. Motivation & Privacy Threat Model
3. Problem Statement & Core Research Question
4. System Architecture (Local Client vs. Server)
5. Dataset & Leakage-Free Pipeline
6. Importance-Guided LDP Allocation Math
7. Experimental Setup
8. Results: Privacy-Utility Trade-off Charts
9. Live Web Application Demo (APK Scanner & Dashboard)
10. Limitations, Future Work & Conclusion
