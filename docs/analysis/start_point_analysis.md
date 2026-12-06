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

The model gained too: on the same 150 training lesions, hit went from 60.4 % to 63.2 %.

### Why it is no longer needed

1. **uniGradICON replaced it.** Start point v3 (uniGradICON) is better than v2 on every organ. Over all lesions it went
   from median 4.4 to 2.2 mm and from 80.4 to 88.7 % within 10 mm, and on val from 63.7 to 76.4 % within 10 mm. It also
   fixed part of the big misses that local registration could not reach (it only searches about ± 25 mm): for v2
   starts more than 16 mm off, within 10 mm went from 0 to 39.6 %. With the same model setup, hit went from 65.4 to 70.3 %.
2. **uniGradICON never used it.** uniGradICON's follow-up cube is centred on the v1 point, not on the v2 point. So local
   registration was only the fallback where uniGradICON failed.
3. **It used information we do not have at use time.** To leave the lesions out of the match, it read the true baseline
   masks of all lesions. At use time we only get the two CT scans and one click, so a deployed version would have
   needed a different design anyway.
4. **It cost a lot of code for those 4 points.** It took its own module (`local_registration.py`, ~190 lines), 15
   settings, the SimpleITK dependency and a `START_FROM` switch, and it was part of the cache folder hash. Run
   multi-threaded it was not repeatable, and single-threaded it was slow.
5. Removing it had no effect on the results, and it simplified the model and sped it up.
