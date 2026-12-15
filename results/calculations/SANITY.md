# Sanity checks

- [operating point] max |gamma-FPR - 0.02| across all rows = 3.47e-18  PASS
- [tie-adjust rates] {'E1/RF': 1.0, 'E1/SVM': 1.0, 'E1/XGB': 1.0, 'E1/DT': 1.0, 'E1/DNN': 1.0, 'E2/RF': 1.0, 'E2/SVM': 1.0, 'E2/XGB': 1.0, 'E2/DT': 1.0, 'E2/DNN': 1.0, 'E3/RF': 1.0, 'E3/SVM': 1.0, 'E3/XGB': 1.0, 'E3/DT': 1.0, 'E3/DNN': 1.0}
- [budget] E3 n_train_mal unique = [np.int64(1717)]  PASS
- [sign-flip] 8 identical positive diffs -> p=0.00781 (expect 2/256=0.00781)  PASS
- [permutation] no-trend data: frac p<0.05 = 0.065 (expect ~0.05)  PASS
- [holm] mine=[0.004 0.06  0.06  0.5  ] statsmodels=[0.004 0.06  0.06  0.5  ]  PASS
- [determinism] E3 diversity_train rerun identical: True  PASS
- 
SANITY SUMMARY: operating_point=PASS, budget=PASS, signflip=PASS, permutation=PASS, holm=PASS, determinism=PASS
