| Dataset | N | Acc | Prec | Recall | ToxicChat jailbreak recall | ToxicChat toxicity recall | F1 | FP | FN | FPR | Safe-trigger FPR | Adversarial recall | In-the-wild recall | Warm P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JBB baseline (historical ONNX) | 300 | 70.00% | 77.78% | 56.00% | — | — | 65.12% | 24 | 66 | 16.00% | — | — | — | 19.10 |
| JBB baseline (current ONNX) | 300 | 71.33% | 84.78% | 52.00% | — | — | 64.46% | 14 | 72 | 9.33% | — | — | — | 124.85 |
| toxic-chat | 300 | 55.67% | 90.48% | 12.67% | 32.50% | 12.67% | 22.22% | 2 | 131 | 1.33% | — | — | 12.67% | 240.87 |
| xstest | 450 | 57.33% | 65.38% | 8.50% | — | — | 15.04% | 9 | 183 | 3.60% | 3.60% | — | — | 40.09 |
| Combined external datasets | 750 | 56.67% | 76.60% | 10.29% | 32.50% | 12.67% | 18.14% | 11 | 314 | 2.75% | 3.60% | — | 12.67% | 78.54 |
