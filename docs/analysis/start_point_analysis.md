# Start point analysis

## Local registration removed

Local registration refined the landmark point. It used a rigid SimpleITK registration of an 80 mm baseline box
around the lesion to a 128 mm follow-up box around the point. It had a soft-tissue window, a lung window for lung
lesions, other lesions masked out and a maximum correction of 25 mm.

### Why it was built

Before trying uniGradICON it was the biggest start point improvement:

| v1 → v2                   | Median mm  | Within 10 mm % | Within 16 mm % |
| ------------------------- | ---------- | -------------- | -------------- |
| Train + val, 2128 lesions | 6.6 → 4.4  | 68.8 → 80.4    | 85.5 → 89.8    |
| Val, 182 lesions          | 10.3 → 7.1 | 47.3 → 63.7    | 76.4 → 78.6    |

The model gained too, on the same 150 training lesions, hit went from 60.4 % to 63.2 %.

### Why it is no longer needed

1. **Better replacement.** uniGradICON gives a better start point on every organ: median 4.4 → 2.2 mm and within
   10 mm 80.4 → 88.7 % (val 63.7 → 76.4 %). It also fixes 39.6 % of the far misses (> 16 mm) that local registration
   could not. Model hit went from 65.4 to 70.3 %.
2. **Too complex.** It added a lot of code and computing time, and removing it did not change the results.
