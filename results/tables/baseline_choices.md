# Choices the baseline papers or the plan do not specify

All were made before any baseline result was seen. None was changed afterwards.

**All baselines**
- They do not use our registry of known changes, because it is part of our method.
- They have no WARN level, so a review is a month they flag.
- They flag a month when the score is above the limit. Ours flags at or above it.

**B0 static rules** (no paper; first written in PLAN.md)
- Two violation shares were added to the plan's list: exact duplicates, and days without trips as a share of the month. A careful rule writer would check both.
- The minimum limit of 0.001 is applied after multiplying by the tolerance.
- There are no rules for medians, percentiles, the night share or the mix of known codes.
- The tolerance does not change the limits for trips per day (0.8 and 1.2).

**B1 k-NN** (Redyuk et al., 2021)
- It uses the 17 numeric columns, including codes and zones. It has no statistics for the two time columns, the text column or the number of rows.
- Completeness is used for the 10 columns whose null share is in the profile, plus VendorID and RatecodeID. It is not available for extra, mta_tax, tip, tolls and improvement surcharge.
- A statistic that never changed in the past has no range to scale by, so its raw difference is used (the default of scikit-learn's MinMaxScaler).
- A statistic that is empty in this month or in any past month is left out.
- The distance is not adjusted for the number of statistics.

**B2 AVH-lite, simplified** (Tu et al., 2023)
- The paper's constraint-selection step is left out: every scored metric is used, and the worst one decides.
- It uses the same floors, metric list and logarithm for trips per day as our method.
- The standard deviation is the sample version (divides by n - 1).
- A metric needs at least 4 past values, as in our method.

**B3 Prophet** (a forecasting tool, not a published data quality method)
- Trend and other options keep Prophet's defaults. Each month is dated on its first day.
- The half-width is half the distance between the two ends of the 95% interval.
- The floor of a level metric is 2% of the forecast. Trips per day are forecast as logarithms.
- The starting threshold is 1, which is the edge of the interval when the floor is ignored.
