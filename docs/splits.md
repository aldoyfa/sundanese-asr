# Data splits

Speaker-independent 5-fold split (see `src/split.py`). Minutes count usable segments only.

| Fold | Test speakers | Validation | Train speakers | Train min | Val min | Test min |
|---|---|---|---|---|---|---|
| 1 | S01 + S06 | S07 | S02, S03, S04, S05, S08, S09, S10 | 80.6 | 9.6 | 25.6 |
| 2 | S02 + S07 | S06 | S01, S03, S04, S05, S08, S09, S10 | 80.0 | 12.9 | 23.0 |
| 3 | S03 + S08 | S05 | S01, S02, S04, S06, S07, S09, S10 | 79.4 | 14.8 | 21.7 |
| 4 | S04 + S09 | S10 | S01, S02, S03, S05, S06, S07, S08 | 85.1 | 9.7 | 21.0 |
| 5 | S05 + S10 | S01 | S02, S03, S04, S06, S07, S08, S09 | 78.6 | 12.8 | 24.6 |
