# Project Log

## 2026-11-03
* **Activity:** Completed phone check with Samsung Galaxy S24. Verified raw GNSS logging and ensured all columns needed were present in test log. 
* **Decided:** Using Samsung S24 as the primary logging device. Picked the location we will test at.
* **Next:** Continue measurements with Phase 0 baseline sessions.

## 2026-11-04
* **Activity:** Completed recording Session 0 baseline for a calm weather day.
* **Decided:** Upcoming Sessions schedule. Set up initial reference data under calm conditions for benchmark purposes.
* **Next:** Record Session 1, 2.

## 2026-11-05
* **Activity:** Completed recording Session 1, started recording Session 2
* **Decided:** Plans on parsing the raw GNSS data.
* **Next:** Record Session 0 baseline for windy weather day. Finish recording South and West for both 1m and 4m.

## 2026-11-06
* **Activity:** Completed recording Session 0 baseline for windy weather day.
* **Decided:** Schedule for next field day.
* **Next:** Record Session 4 and Session 5.

## 2026-11-08
* **Activity:** Completed recording Session 4 and Session 5.
* **Decided:** Schedule for next field day.
* **Next:** Record Session 3.

## 2026-11-12
* **Activity:** Completed recording Session 3.
* **Decided:** Plans for extending parser to read multiple files at a time.
* **Next:** Upload all files, videos, and photos. Schedule and plan upcoming weeks.

## Detector pipeline
* Integrated session-aware 2-second GNSS features, versioned interval labels, and a configurable three-feature rule into the existing parser and analysis workflow.
* Phase 0 Calm noise calibrates strict `drop > 3 * noise_std` satellite hits; Phase 0 Windy and Phases 4-5 are held out for testing. Pass windows use clean pre-event references, excluding all logged event intervals.
* The detector output directory retains only `window_features.csv`, `detector_predictions.csv`, and the exploratory detection-rate versus false-alarms figure. The figure uses walking Phases 1–5 and both Phase 0 Calm and Windy baselines.
* Held-out performance is limited by the available two positive session groups (Phases 4 and 5); the all-walking-phases curve is exploratory, not an independent test result.
