# Datasheets

## Hillstrom MineThatData E-Mail Analytics Challenge (2008)

| Item | Detail |
|---|---|
| Publisher | Kevin Hillstrom, MineThatData (blog post, March 2008) |
| Access | Direct CSV: http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv (SHA-256 recorded by `ml.cli download`) |
| Licence | **Not stated** by the publisher. Used with attribution for research and education; no commercial claim. |
| Real or synthetic | Real customer data from a US online retailer, anonymised (no identifiers). |
| Design | Randomised experiment: customers who bought in the last 12 months were randomly assigned to *men's merchandise e-mail*, *women's merchandise e-mail* or *no e-mail*, and tracked for two weeks. |
| Size | 64,000 rows × 12 columns. Arms: 21,307 / 21,387 / 21,306. No missing values. |
| Features used | recency (months), history (past-year spend, $), mens, womens (bought each category), zip_code (Urban/Suburban/Rural; spelled "Surburban" in the source), newbie, channel (Phone/Web/Multichannel) |
| Excluded | `history_segment` (binned copy of `history`), outcomes `visit`, `conversion`, `spend` |
| Targets | visit (primary), conversion (~1%, too sparse for ranking), spend |
| Randomisation check | Pre-campaign feature means are near-identical across arms (shown in the app). |
| Known limitations | 2008, single US retailer, 2-week window, small effects, only buyers from the last 12 months. |

## Criteo Uplift Prediction Dataset v2.1

| Item | Detail |
|---|---|
| Publisher | Criteo AI Lab |
| Access | https://huggingface.co/datasets/criteo/criteo-uplift (file `criteo-research-uplift-v2.1.csv.gz`, 297 MB). The original `go.criteo.net` link failed during our check on 13 Dec 2026 (its storage host no longer resolves). |
| Licence | CC BY-NC-SA 4.0 (non-commercial, share-alike). Citation: Diemert, Betlei, Renaudin, Amini, *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018. |
| Real or synthetic | Real advertising experiment; features are anonymised and projected (f0–f11), so they cannot be interpreted in business terms. |
| Size | 13,979,592 rows. We use a seeded uniform random 15% sample (~2.1M rows). |
| Important quirk | **The file is sorted by treatment.** The first 2M rows are all treated, so any "head" sample is invalid. We stream the whole file and sample uniformly. |
| Sample check | Treated share .850, visit .0471, conversion .0029, matching the published .85 / .04699 / .00292. |
| Features used | f0–f11 |
| Excluded | `exposure` (post-treatment: whether the ad was actually shown, which is leakage), outcomes `visit`, `conversion` |
| Target | visit (primary) |
| Known limitations | Advertising, not e-mail; no explainable features; 85/15 treatment split. |
