# FRAUDTRACE_ML - held-out test results

| Module | Test n | Accuracy | Precision | Recall | F1 | ROC-AUC | Train-Test F1 gap | Split |
|---|---|---|---|---|---|---|---|---|
| Phishing URL (raw URL text) | 2807 | 0.9120 | 0.9485 | 0.8679 | 0.9064 | 0.9736 | +0.0936 | registered-domain-disjoint (StratifiedGroupKFold) |
| Phishing URL (111 precomputed features) | 8611 | 0.9583 | 0.9591 | 0.9626 | 0.9608 | 0.9924 | +0.0300 | random stratified (no domain/URL column available for grouping) |
| Scam / spam SMS | 734 | 0.9877 | 0.9545 | 0.9438 | 0.9492 | 0.9976 | +0.0452 | template-disjoint (digits-normalised text prefix groups) |
| Phishing e-mail | 800 | 0.9925 | 0.9818 | 0.9908 | 0.9863 | 0.9999 | +0.0128 | template-disjoint (normalised subject+body prefix groups) |
| Image manipulation | - | not trained: no training data in the supplied package | | | | | | |
| Document fraud | 24 | 0.8333 | 0.7333 | 1.0000 | 0.8462 | 0.9860 | +0.0200 | stratified random |
| Audio deepfake | - | not trained: no training data in the supplied package | | | | | | |
| Deepfake image (faces_real_fake) | 185 | 0.8865 | 0.8435 | 0.9700 | 0.9023 | 0.9529 | +0.0809 | stratified random |

Scores describe the held-out test split of the supplied datasets only. See README 'Known weaknesses' - several datasets have collection biases that make these numbers optimistic.
