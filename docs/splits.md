# Data splits

Speaker-independent 5-fold split (see `src/split.py`). Minutes count usable segments only.

| Fold | Test speakers | Validation | Train speakers | Train min | Val min | Test min |
|---|---|---|---|---|---|---|
| 1 | S01 + S06 | S07 | S02, S03, S04, S05, S08, S09, S10 | 79.7 | 9.6 | 25.2 |
| 2 | S02 + S07 | S06 | S01, S03, S04, S05, S08, S09, S10 | 78.9 | 12.7 | 22.9 |
| 3 | S03 + S08 | S05 | S01, S02, S04, S06, S07, S09, S10 | 78.6 | 14.6 | 21.3 |
| 4 | S04 + S09 | S10 | S01, S02, S03, S05, S06, S07, S08 | 84.0 | 9.7 | 20.7 |
| 5 | S05 + S10 | S01 | S02, S03, S04, S06, S07, S08, S09 | 77.6 | 12.6 | 24.3 |
