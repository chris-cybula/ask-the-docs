# Experiments
Each run changes one thing against the baseline of its own mode (full or retrieval). Numbers in brackets are the difference from that baseline, in percentage points for rates.

| Run | Hit @5 | MRR @5 | Hit @20 | Not covered → I don't know | Correct | Cited expected | Cost | First word |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline (full) | 100% | 0.94 | 100% | 100% | 86% | 70% | $0.015 | 0.7 s |
| baseline (retrieval) | 100% | 0.94 | 100% | 60% | – | – | $0.000 | – |
| sonnet (full) | 100% (=) | 0.94 (=) | 100% (=) | 100% (=) | 92% (+6) | 68% (-2) | $0.347 | 0.8 s |
| no-rerank (retrieval) | 98% (-2) | 0.78 (-0.16) | 100% (=) | 0% (-60) | – | – | $0.000 | – |
| vector-only (retrieval) | 100% (=) | 0.94 (=) | 100% (=) | 60% (=) | – | – | $0.000 | – |
| keyword-only (retrieval) | 78% (-22) | 0.72 (-0.22) | 84% (-16) | 80% (+20) | – | – | $0.000 | – |
| chunks-250 (retrieval) | 100% (=) | 0.94 (=) | 100% (=) | 60% (=) | – | – | $0.000 | – |
| chunks-600 (retrieval) | 100% (=) | 0.95 (+0.01) | 100% (=) | 80% (+20) | – | – | $0.000 | – |
| voyage-4-lite (retrieval) | 100% (=) | 0.94 (=) | 100% (=) | 60% (=) | – | – | $0.000 | – |
| langchain (retrieval) | 100% (=) | 0.94 (=) | 100% (=) | 60% (=) | – | – | $0.000 | – |
