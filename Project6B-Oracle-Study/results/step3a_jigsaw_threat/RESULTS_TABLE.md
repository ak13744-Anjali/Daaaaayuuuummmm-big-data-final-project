# Step 3A results (SIMULATED gold-label acquisition — NOT LLM)

target=threat, test_prev=0.0029, supervised ceiling AP=0.3905


## S0 random (20 seeds)

| budget | pos μ | fail% | Wilson fail CI | cond AP (n) | ITT AP |
|---|---|---|---|---|---|
| 100 | 0.2 | 75 | [0.53,0.89] | 0.097 (n=5) | 0.027 |
| 250 | 0.7 | 50 | [0.30,0.70] | 0.083 (n=10) | 0.043 |
| 500 | 1.6 | 15 | [0.05,0.36] | 0.105 (n=17) | 0.090 |
| 1000 | 3.0 | 0 | [0.00,0.16] | 0.141 (n=20) | 0.141 |

## S1 query top-K (per frozen paraphrase)

| query | budget | pos | status | AP |
|---|---|---|---|---|
| q1_plain | 100 | 0 | single_class_failure | NA |
| q2_intent | 100 | 0 | single_class_failure | NA |
| q3_direct | 100 | 2 | ok | 0.092 |
| q1_plain | 250 | 2 | ok | 0.016 |
| q2_intent | 250 | 2 | ok | 0.009 |
| q3_direct | 250 | 8 | ok | 0.259 |
| q1_plain | 500 | 3 | ok | 0.031 |
| q2_intent | 500 | 6 | ok | 0.207 |
| q3_direct | 500 | 14 | ok | 0.253 |
| q1_plain | 1000 | 4 | ok | 0.190 |
| q2_intent | 1000 | 10 | ok | 0.255 |
| q3_direct | 1000 | 17 | ok | 0.290 |

## References

- zero-shot query AP: {'q1_plain': 0.0032880026209994766, 'q2_intent': 0.006401853120186209, 'q3_direct': 0.01184825129269157}
- supervised ceiling AP: 0.3905