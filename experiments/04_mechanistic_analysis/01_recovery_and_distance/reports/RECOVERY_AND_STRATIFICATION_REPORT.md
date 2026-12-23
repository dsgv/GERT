# GERT Mechanistic Recovery & Stratification Analysis (Paper Section 4.6)

Evaluated with candidate budget Top-K = 15 across SpiderUnion, BirdUnion, and SynLink.

## 1. Overall Table CR Transition & Recovery (Table 6 & Table 7)

| Dataset | DR Table CR | GERT Table CR | ΔCR | Table Recovery | Query Gain | Query Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SpiderUnion | 88.21% | 95.82% | +7.60% | 55.26% | 64.52% | 0.00% |
| BirdUnion | 74.19% | 91.11% | +16.92% | 59.89% | 66.89% | 0.46% |
| SynLink | 65.56% | 81.80% | +16.24% | 49.53% | 51.05% | 2.05% |


## 2. SpiderUnion Recovery by FK Distance (Table 8)

| Dist. | Missed | Recovered | Rate (%) |
| :--- | :--- | :--- | :--- |
| 1-hop | 30 | 21 | 70.00% |
| 2-hop | 2 | 0 | 0.00% |
| 3+ hops | 0 | 0 | 0.00% |
| N/A | 0 | 0 | 0.00% |


## 2. BirdUnion Recovery by FK Distance (Table 8)

| Dist. | Missed | Recovered | Rate (%) |
| :--- | :--- | :--- | :--- |
| 1-hop | 238 | 208 | 87.39% |
| 2-hop | 16 | 12 | 75.00% |
| 3+ hops | 0 | 0 | 0.00% |
| N/A | 0 | 0 | 0.00% |


## 2. SynLink Recovery by FK Distance (Table 8)

| Dist. | Missed | Recovered | Rate (%) |
| :--- | :--- | :--- | :--- |
| 1-hop | 310 | 224 | 72.26% |
| 2-hop | 72 | 28 | 38.89% |
| 3+ hops | 0 | 0 | 0.00% |
| N/A | 0 | 0 | 0.00% |
