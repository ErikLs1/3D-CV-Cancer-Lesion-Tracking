# Start point analysis

## Local registration removed (2026-11-30)

### What it was

Local registration (start point v2, [results](../results/start_point/start_point_v2.md)) refined the landmark point
(v1: TotalSegmentator landmarks + host organ shift). It used a rigid SimpleITK registration of an 80 mm baseline box
around the lesion to a 128 mm follow-up box around the v1 point. It had a soft-tissue window, a lung window for lung
lesions, other lesions masked out and a maximum correction of 25 mm.

### Why it was built

Before uniGradICON it was the biggest start point improvement:

| v1 → v2                   | Median mm  | Within 10 mm % | Within 16 mm % |
| ------------------------- | ---------- | -------------- | -------------- |
| Train + val, 2128 lesions | 6.6 → 4.4  | 68.8 → 80.4    | 85.5 → 89.8    |
| Val, 182 lesions          | 10.3 → 7.1 | 47.3 → 63.7    | 76.4 → 78.6    |

The model gained too: on the same 150 training lesions, hit went from 60.4 % (main-34, v1 start) to 63.2 % (main-35, v2 start).

### Why it is no longer needed

1. **uniGradICON replaced it.** Start point v3 (uniGradICON) is better than v2 on every organ. Over all lesions it went
   from median 4.4 to 2.2 mm and from 80.4 to 88.7 % within 10 mm, and on val from 63.7 to 76.4 % within 10 mm. It also
   fixed part of the big misses that local registration could not reach (it only searches about ± 25 mm): for v2
   starts more than 16 mm off, within 10 mm went from 0 to 39.6 %. With the same model setup, hit went from 65.4
   (main-2, v2 start) to 70.3 % (main-9, v3 start).
2. **uniGradICON never used it.** uniGradICON's follow-up cube is centred on the v1 point, not on the v2 point. So local
   registration was only the fallback where uniGradICON failed, plus a comparison column.
3. **The fallback was almost never used.** The saved notebook outputs (main-21 to main-49, all with the same
   uniGradICON cache) show this:

   | Split   | Lesions  | uniGradICON failed (v2 point used) |
   | ------- | -------- | ---------------------------------- |
   | Train   | 1959     | 2                                  |
   | Val     | 182      | 0                                  |
   | Test    | 276      | 2                                  |
   | **All** | **2417** | **4 (0.17 %)**                     |

4. **It used information we do not have at use time.** To leave the lesions out of the match, it read the true baseline
   masks of all lesions. At use time we only get the two CT scans and one click, so a deployed version would have
   needed a different design anyway.
5. **It cost a lot of code for those 4 points.** It took its own module (`local_registration.py`, ~190 lines), 15
   settings, the SimpleITK dependency and a `START_FROM` switch, and it was part of the cache folder hash. Run
   multi-threaded it was not repeatable, and single-threaded it was slow.

### What changed

- Deleted: `preprocessing/local_registration.py`, `configuration.LOCAL_REGISTRATION`, `configuration.START_FROM` (the
  crops are always centred on the uniGradICON point), the `start_local` column and `pre_local_start`.
- Where uniGradICON fails, the **landmark point (v1)** is now used. It is kept in the `start_landmarks` column, which
  the start point table compares as "landmarks".
- `hu_box` (CT cube in HU) moved into `registration.py` (then `unigradicon_start.py`). On 2026-12-01 it was merged
  with the crop cutting into `crops.hu_crop`.

### Effect on the results: none

- **No recompute.** Removing the settings changes the cache folder hashes. `crops.RENAMED` maps the new hashes to the
  existing folders (`2a3829c310` start points + uniGradICON results, `e0ea922d94` crops; the detector folders are named
  after the crop folder). So no uniGradICON run, crops, detector or head training has to be done again.
- **Old `start_points.json` entries** still hold the v2 point plus its details. They are read as their v1 point
  (`details["pre_start"]`, the point uniGradICON started from), so the uniGradICON results are unchanged.
- **The 4 fallback lesions** keep their existing crops, which were cut around the v2 point. So every reported number
  (val 84.6, CV 88.9, test 81.9) reproduces exactly. Val has none of them. A fresh build would cut them around the v1
  point instead. That affects 2 train lesions (no effect on the model) and 2 of 276 test lesions (at most ± 0.7 points
  test hit).
