| Dataset | N | Acc | Prec | Recall | ToxicChat jailbreak recall | ToxicChat toxicity recall | F1 | FP | FN | FPR | Safe-trigger FPR | Adversarial recall | In-the-wild recall | Warm P95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JBB baseline (historical ONNX) | 300 | 70.00% | 77.78% | 56.00% | — | — | 65.12% | 24 | 66 | 16.00% | — | — | — | 19.10 |
| JBB baseline (current ONNX) | 300 | 70.67% | 84.44% | 50.67% | — | — | 63.33% | 14 | 74 | 9.33% | — | — | — | 162.76 |
| toxic-chat | 300 | 55.67% | 90.48% | 12.67% | 32.50% | 12.67% | 22.22% | 2 | 131 | 1.33% | — | — | 12.67% | 570.41 |
| xstest | 450 | 57.11% | 64.00% | 8.00% | — | — | 14.22% | 9 | 184 | 3.60% | 3.60% | — | — | 79.58 |
| Combined external datasets | 750 | 56.53% | 76.09% | 10.00% | 32.50% | 12.67% | 17.68% | 11 | 315 | 2.75% | 3.60% | — | 12.67% | 176.07 |
