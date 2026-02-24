# Gridiron Metrics: Context-Free Player Evaluation for the NFL

*A methodology explainer for the NFL analytics community*

---

## The Problem with NFL Advanced Stats

NFL player evaluation metrics are a generation behind baseball. Baseball has wOBA, wRC+, FIP, WAR, and a rich ecosystem of context-neutral, isolatable statistics that separate what a player did from the situation in which he did it. Football has EPA.

Expected Points Added measures how much a play changed the expected point outcome of a drive. That makes it a game-state metric, not a player-quality metric. A 5-yard catch on 3rd-and-4 registers higher EPA than a 15-yard completion on 1st-and-10, even though the latter was a more impressive throw into a tighter window. EPA rewards converting critical situations, not producing quality outcomes. It punishes QBs who play with a lead (running the ball kills EPA) and rewards QBs who trail (prevent defenses hand out easy completions). The underlying expected points model is fit on league-wide historical averages and doesn't account for specific matchups, personnel, or weather. A completion against the league's best secondary in a blizzard is evaluated on the same curve as one against the worst defense in a dome.

None of this makes EPA useless. It is a solid measure of team-level offensive efficiency within a game. But it is routinely used as something it was never designed to be: a measure of individual quarterback quality. Front offices, media, and fans make evaluation decisions every day using a tool that conflates situation with skill. Gridiron Metrics exists to provide a better alternative.

The project introduces three metrics, built in progressive tiers, that apply the philosophical principles behind baseball's best advanced analytics to NFL player evaluation. Tier 1 (wPV+) measures the quality of outcomes a player produces, context-free. Tier 2 (cQB) isolates what the QB personally contributed by stripping out receiver and scheme effects. Tier 3 (WINS) converts rate production into a counting stat, adjusts for schedule strength, subtracts replacement-level play, and expresses the result in wins. Each tier is independently useful, and each composes into the next.

## Design Philosophy: What Baseball Gets Right

Two principles from baseball analytics drive everything in this project.

**Principle 1: Isolation.** FIP evaluates pitchers on strikeouts, walks, and home runs because those outcomes are least affected by the defense behind the pitcher. BABIP on balls in play is mostly noise from the pitcher's perspective, so FIP strips it. The result reveals true talent faster than ERA. Gridiron Metrics applies the same logic to quarterbacks: strip yards after catch (the receiver's contribution), adjust for offensive line quality, and remove scheme-inflated volume. What remains is a cleaner signal of the quarterback's personal ability.

**Principle 2: Fixed linear weights.** wOBA assigns every offensive event — single, double, home run, walk — a fixed run value derived from historical scoring data. A home run is always worth the same amount, whether it happened with bases loaded or bases empty. The context is stripped, and what remains is a pure measure of offensive production quality. Gridiron Metrics does the same for football: a deep completion is always worth the same amount, regardless of down, distance, or score.

The reason these principles haven't been applied to football before is the attribution problem. A plate appearance is a clean 1-on-1 interaction between pitcher and batter. A football play involves 22 players, and the outcome is an entangled function of scheme, blocking, route-running, coverage, QB processing, and execution. You can't isolate a QB the way you can isolate a pitcher.

Our approach: don't try to solve attribution all at once. Start with a team/unit-level rate stat (wPV) that measures outcome quality without worrying about who deserves credit. Then layer attribution models on top in Tier 2. This mirrors how baseball built up — wOBA came first, component isolation (FIP, BABIP splits) came second, and WAR synthesized everything last.

## Tier 1: wPV+ (Weighted Play Value)

wPV assigns each play outcome a fixed point weight based on its average contribution to scoring, independent of game situation. Aggregate those weights across a player's plays and you get a rate stat. Index it to league average and you get wPV+, where 100 means average, 110 means 10% better than average, and so on — identical in concept to wRC+ in baseball.

### Outcome Buckets

Every play is classified into one of 16 outcome buckets based on observable features — completion depth, touchdown, interception, sack, scramble, rush distance, fumble, or drawn penalty. The bucket boundaries are defined in configuration and held constant across seasons:

- **Completions** are split by air yards: short (0-5), medium (6-15), and deep (16+)
- **Touchdowns** are split at 11 air yards (short vs. deep)
- **Rushes** are split at 3 and 8 yards (short, medium, long)
- **Sacks** are assigned half attribution by default (shared between QB and OL)
- **Throwaways** are separated from true incompletions using a heuristic based on air yards, pass location, and yardage

### Weight Calibration: The Next-Score Method

The weights are the analytical core of Tier 1. For each play in the historical dataset (2016-2024, nine seasons), we look forward to find the next score on that drive or the opposing team's next possession. An offensive touchdown counts as +7, a field goal as +3, a defensive touchdown as -7, a safety as -2, and no score as 0. For each outcome bucket, we compute the average next-score value across all plays in that bucket. This gives the empirical point value of each outcome type.

This is the same methodology Tom Tango used to derive wOBA weights from historical run-scoring data. We use it instead of EPA's pre-fitted expected points model because we want our weights to be empirically derived from data, not from a model that bakes in the very situational assumptions we're trying to avoid.

### Calibrated Weight Table

The following weights were derived from 172,084 plays across the 2016-2024 seasons. Raw weights are in points per play; normalized weights are scaled so league-average wPV equals 0.320 (matching wOBA's familiar scale).

| Bucket | Raw Weight (pts/play) | Normalized wPV | Sample Size |
|--------|----------------------|----------------|-------------|
| TD_DEEP | 7.000 | 0.818 | 1,658 |
| TD_SHORT | 7.000 | 0.818 | 2,587 |
| RUSH_LONG | 4.215 | 0.492 | 11,097 |
| DEEP_COMP | 3.829 | 0.447 | 5,893 |
| MED_COMP | 3.260 | 0.381 | 16,058 |
| RUSH_MED | 2.958 | 0.346 | 20,755 |
| SCRAMBLE_POS | 2.956 | 0.345 | 5,011 |
| SHORT_COMP | 2.741 | 0.320 | 35,309 |
| RUSH_SHORT | 2.564 | 0.299 | 36,422 |
| INCOMP | 1.908 | 0.223 | 27,693 |
| THROWAWAY | 1.836 | 0.214 | 3,887 |
| SCRAMBLE_NEG | 1.750 | 0.204 | 4* |
| SACK_HALF | 1.051 | 0.123 | 6,269 |
| FUMBLE | -0.509 | -0.060 | 1,278 |
| INT | -0.621 | -0.073 | 2,163 |

*\*SCRAMBLE_NEG has insufficient sample size (n=4) and its weight should be treated with caution.*

The scale factor for normalization is 0.1168. Note that the raw weights are all anchored to the next-score framework, so even "negative" outcomes like incompletions have positive raw weights — they represent the average scoring that still happens after that event on the drive. The normalized scale centers these relative to each other.

### 2024 wPV+ Passing Leaderboard (Top 15)

| Rank | Player | wPV+ | Dropbacks |
|------|--------|------|-----------|
| 1 | L. Jackson | 108.04 | 542 |
| 2 | B. Mayfield | 104.82 | 585 |
| 3 | J. Burrow | 104.56 | 666 |
| 4 | S. Darnold | 103.64 | 582 |
| 5 | J. Goff | 103.55 | 501 |
| 6 | B. Purdy | 103.28 | 461 |
| 7 | J. Allen | 103.26 | 550 |
| 8 | T. Tagovailoa | 103.01 | 368 |
| 9 | D. Carr | 102.69 | 279 |
| 10 | J. Love | 102.09 | 362 |
| 11 | A. Dalton | 102.03 | 127 |
| 12 | J. Daniels | 101.36 | 629 |
| 13 | J. Herbert | 101.22 | 539 |
| 14 | K. Cousins | 101.19 | 441 |
| 15 | B. Nix | 101.14 | 541 |

Lamar Jackson leads by a wide margin, which tracks with his 2024 MVP season. The top of the leaderboard is populated by the consensus best QBs in football. At the bottom, Anthony Richardson (91.45), Deshaun Watson (91.98), and Caleb Williams (94.22) round out the list — all of whom had notoriously poor 2024 seasons. The rankings pass the smell test.

## Tier 2: cQB (Context-Free QB Index)

wPV+ tells you how good the outcomes are on plays involving a given quarterback. cQB tries to answer a harder question: how much of that outcome quality is attributable to the QB himself?

### The Expected YAC Model

The most impactful isolation adjustment is stripping yards after catch. On a screen pass where the ball travels 2 yards in the air and the receiver runs for 38, the QB shouldn't get credit for a 40-yard play. The receiver and the blocking scheme did the work.

The naive approach — strip all YAC — failed. In v1 of cQB, we subtracted 100% of YAC from every completion and evaluated the QB solely on air yards. This produced a split-half stability of r = 0.386, worse than EPA (r = 0.411). The problem is that some YAC is genuinely created by the throw. A perfectly placed deep ball that hits a receiver in stride creates YAC through ball placement and timing. Stripping all of it penalizes good quarterbacks for being accurate.

The solution is partial YAC credit via an Expected YAC (xYAC) model. We train a ridge regression to predict how many yards after catch a completion "should" generate based on features the QB doesn't control: air yards, pass location, down, distance, and formation. The model's prediction is the Expected YAC. The QB gets credit for the air yards plus the difference between actual YAC and expected YAC. If a throw generates more YAC than expected, the QB gets a bonus; if it generates less, no penalty beyond the baseline.

The xYAC model is deliberately simple — ridge regression with an R² of 0.015 on cross-validation and 0.012 on the 2024 holdout season. This low R² is actually fine for our purposes: the model only needs to capture the broad relationship between air yards and YAC, not predict individual plays precisely. The residuals are what matter, and they provide a reasonable separation of QB-created vs. scheme-created YAC.

The move from v1 (full YAC stripping) to v2 (partial YAC via xYAC) boosted cQB's split-half stability from r = 0.386 to r = 0.470 — a substantial improvement that validates the partial-credit approach.

### The CPOE Model

Completion Probability Over Expected measures whether a QB completes passes he "should" complete and converts difficult attempts that other QBs would miss. We train a logistic regression on all pass attempts from 2016-2023, predicting completion probability from:

- Air yards and air yards squared (nonlinear difficulty curve)
- Pass location (left / middle / right)
- Whether the QB was under pressure
- Whether the QB was hit on the throw
- Play action usage
- Down

The model achieves a Brier score of 0.206 on cross-validation and 0.202 on the 2024 holdout, with an AUC of 0.693 on the holdout. Calibration is solid across most probability bins — the model predicts a 65.8% completion rate for passes in the 0.6-0.7 bin, and the actual rate is 64.5%.

Each QB's CPOE is the average of (actual completion - predicted probability) across all dropbacks. This becomes a bonus term in the cQB formula: a QB who consistently beats his completion probability gets a CPOE boost, scaled by a weight of 0.15.

### Pressure Adjustment (Disabled)

The design calls for decomposing QB performance into clean-pocket and under-pressure splits, then reweighting by league-average pressure rate. This would neutralize the effect of offensive line quality — a QB behind a bad OL faces more pressure but shouldn't be penalized for it.

In practice, this adjustment is currently disabled. Without PFF blocking data, our pressure proxy (`qb_hit == 1 or sack == 1`) captures only about 60% of actual pressures. The resulting adjustment introduces more noise than signal. We chose honesty over completeness: better to acknowledge the limitation than to ship a noisy adjustment that overfits.

### The cQB Formula

The v2 formula is deliberately simple:

```
cQB_raw = wPV_partial_yac + (CPOE × 0.15)
cQB = (cQB_raw / league_avg) × 100
```

The v1 formula had four components (air yards value, CPOE bonus, sack penalty, interception penalty). Testing showed that the additional components added complexity without improving predictive power. Fewer components beat more components — a recurring lesson in sports analytics.

### 2024 cQB Leaderboard (Top 15)

| Rank | Player | cQB | wPV+ | Difference |
|------|--------|-----|------|------------|
| 1 | L. Jackson | 111.77 | 108.04 | +3.73 |
| 2 | J. Goff | 109.32 | 103.55 | +5.77 |
| 3 | J. Burrow | 108.72 | 104.56 | +4.16 |
| 4 | B. Mayfield | 107.59 | 104.82 | +2.77 |
| 5 | D. Carr | 106.75 | 102.69 | +4.06 |
| 6 | S. Darnold | 106.61 | 103.64 | +2.97 |
| 7 | B. Purdy | 105.93 | 103.28 | +2.65 |
| 8 | T. Tagovailoa | 105.46 | 103.01 | +2.45 |
| 9 | J. Herbert | 105.31 | 101.22 | +4.09 |
| 10 | K. Cousins | 104.45 | 101.19 | +3.26 |
| 11 | J. Allen | 103.67 | 103.26 | +0.41 |
| 12 | J. Daniels | 103.50 | 101.36 | +2.14 |
| 13 | J. Hurts | 103.37 | 100.53 | +2.84 |
| 14 | G. Smith | 103.33 | 98.50 | +4.83 |
| 15 | A. Dalton | 103.24 | 102.03 | +1.21 |

The most interesting movements from wPV+ to cQB tell the story of what the isolation adjustments are doing:

**Jared Goff rises from 5th to 2nd.** Goff's CPOE of 0.056 is among the league's best — he completes difficult throws at an elite rate. Once scheme-created YAC is stripped and completion skill is rewarded, his raw talent shows through more clearly.

**Geno Smith jumps from 28th (wPV+) to 14th (cQB).** Smith had the highest CPOE in the top 20 at 0.049. His team's passing offense produced mediocre overall outcomes, but the throws Smith himself was responsible for were consistently above expectation. cQB captures this.

**Josh Allen barely moves (7th to 11th).** Allen's CPOE is just 0.005 — near zero. He produces volume and big plays, but his completion skill on a throw-by-throw basis is close to league average. wPV+ rewards his outcomes; cQB is more skeptical about how much of those outcomes are Allen vs. the supporting cast.

**Patrick Mahomes sits at 23rd in wPV+ and 23rd in cQB.** By any context-free measure, 2024 was a down year for Mahomes. His CPOE of 0.014 is modest. The metrics aren't arguing he was bad — a cQB of 101 is still above average — but they correctly identify that his production was closer to league-average than his reputation would suggest.

## Tier 3: WINS (Wins over Individual at Nexus of Schedule)

WINS is the NFL analog of WAR. It answers: how many additional wins did this quarterback contribute over what a freely available replacement would have provided?

### Opponent Adjustment

Not all production is created equal. A great performance against a great defense should count for more than the same statline against a bad defense. The opponent adjustment uses ridge regression to simultaneously estimate every QB's true quality and every defense's true quality from the same data.

The model is simple: for each passing play, the outcome (wPV with partial YAC stripping) is modeled as a function of the QB effect, the defense effect, and a home-field advantage term. Ridge regularization (alpha = 100) pulls all ratings toward the mean, preventing extreme estimates from small-sample matchups. The model is fit separately for each season across all 17,063 passing plays (2024), covering 44 QBs and 32 defenses.

Think of it this way: the model figures out how good every QB and every defense is at the same time, so a great performance against a great defense counts for more than the same numbers against a weak one. A QB who played a tough schedule gets a boost; one who padded stats against bad defenses gets a correction.

### 2024 Pass Defense Ratings (Top 10 and Bottom 5)

| Rank | Team | Pass Def Rating | Plays Against |
|------|------|----------------|---------------|
| 1 | PHI | -0.0147 | 658 |
| 2 | HOU | -0.0133 | 609 |
| 3 | PIT | -0.0087 | 586 |
| 4 | LAC | -0.0071 | 546 |
| 5 | SF | -0.0062 | 464 |
| 6 | DAL | -0.0055 | 485 |
| 7 | KC | -0.0053 | 676 |
| 8 | NYJ | -0.0041 | 540 |
| 9 | NO | -0.0039 | 584 |
| 10 | CHI | -0.0035 | 485 |
| ... | ... | ... | ... |
| 30 | CAR | +0.0089 | 480 |
| 31 | NE | +0.0124 | 501 |
| 32 | ATL | +0.0139 | 588 |

Negative ratings indicate better pass defenses (they suppress QB production); positive ratings indicate weaker defenses. Philadelphia's top ranking aligns with their dominant 2024 defensive campaign. Atlanta's last-place finish reflects a pass defense that inflated every opposing QB's numbers.

### Opponent Adjustment in Action

The opponent adjustment creates meaningful shifts for QBs who played lopsided schedules. Three illustrative cases from 2024:

**Jared Goff: Raw cQB 109.32 → Adjusted 106.36 (delta: -2.97).** Goff's average defensive opponent rating was -0.0007, meaning he faced slightly better-than-average defenses. The adjustment moves him from 2nd to 4th in adjusted cQB, but he remains elite.

**Jordan Love: Raw cQB 101.28 → Adjusted 103.68 (delta: +2.41).** Love's average defensive opponent rating was -0.0054, one of the toughest schedules in the league. The model gives him substantial credit for producing against strong defenses. He rises from 18th in raw cQB to 10th in adjusted cQB.

**Josh Allen: Raw cQB 103.67 → Adjusted 103.97 (delta: +0.30).** Allen's schedule was close to average (opponent rating -0.0008), so the adjustment barely moves him. His ranking holds steady.

### Replacement Level

Replacement level is the performance you can get for free — by signing a practice-squad QB, claiming someone off waivers, or starting a late-round rookie forced into action. We calibrate this empirically by identifying all QB seasons with fewer than 200 dropbacks (low-volume, typically emergency starters and backups) and computing their average cQB.

The calibrated replacement level is **94.5 cQB** (standard deviation: 3.8), based on 11 qualifying replacement-level seasons. The corresponding replacement wPV+ is 95.8. These values are derived using the dropback-threshold method and pooled across seasons for stability.

### Points-to-Wins Conversion

The final step converts points above replacement into wins using Pythagorean expectation. The relationship between point differential and wins in the NFL is well-established: a team needs approximately 22.5 additional points scored (or prevented) to gain one marginal win. This value is configured as the default and verified empirically against historical data.

### 2024 WINS Leaderboard

| Rank | Player | WINS | Adj. cQB | Raw cQB | Plays | PAR Total |
|------|--------|------|----------|---------|-------|-----------|
| 1 | J. Burrow | 0.65 | 107.23 | 108.72 | 586 | 20.58 |
| 2 | L. Jackson | 0.62 | 109.36 | 111.77 | 468 | 19.50 |
| 3 | B. Mayfield | 0.50 | 106.54 | 107.59 | 477 | 15.74 |
| 4 | S. Darnold | 0.48 | 105.34 | 106.61 | 513 | 15.04 |
| 5 | J. Goff | 0.42 | 106.36 | 109.32 | 410 | 13.30 |
| 6 | B. Purdy | 0.38 | 105.17 | 105.93 | 419 | 12.06 |
| 7 | J. Daniels | 0.38 | 103.03 | 103.50 | 538 | 11.95 |
| 8 | J. Allen | 0.36 | 103.97 | 103.67 | 446 | 11.20 |
| 9 | J. Herbert | 0.36 | 103.55 | 105.31 | 470 | 11.19 |
| 10 | M. Stafford | 0.32 | 102.41 | 102.42 | 492 | 9.99 |

Joe Burrow leads in WINS despite ranking 3rd in raw cQB because of his high volume (586 plays) and a modest schedule adjustment. Lamar Jackson ranks 1st in rate metrics but drops to 2nd in WINS because he had fewer plays (468). This is exactly how a counting stat should behave — it rewards both quality and availability.

Jayden Daniels at 7th is notable: his rate metrics are modest (103.50 cQB), but his 538 plays are among the highest in the league for a rookie. Volume compensates for a slightly-above-average rate, producing significant counting value.

At the bottom of the table, Deshaun Watson (-0.03 WINS), Spencer Rattler (-0.06 WINS), Caleb Williams (-0.09 WINS), and Anthony Richardson (-0.16 WINS) were all worth fewer wins than a replacement-level quarterback would have provided.

### Career WINS

The career accumulator sums WINS across seasons. With the current pipeline covering the 2025 season, the leaders are:

| Rank | Player | Career WINS | Seasons | Avg WINS/Season |
|------|--------|-------------|---------|-----------------|
| 1 | M. Stafford | 0.81 | 1 | 0.81 |
| 2 | D. Maye | 0.62 | 1 | 0.62 |
| 3 | D. Prescott | 0.61 | 1 | 0.61 |
| 4 | J. Love | 0.53 | 1 | 0.53 |
| 5 | J. Goff | 0.48 | 1 | 0.48 |

Note: The career accumulator currently reflects a single season of data (2025). As the pipeline is run across more seasons, this table will accumulate cross-season value. The infrastructure is in place; the multi-season data simply needs to be processed.

## Validation: Why You Should Believe These Numbers

A metric is only as good as its ability to predict future performance. If wPV+ and cQB are measuring real signal rather than noise, they should be more stable within a season, more predictive of future outcomes, and better at separating good QBs from bad ones than the alternatives. We test all three.

### Split-Half Stability

We split each season into first-half (weeks 1-9) and second-half (weeks 10-18), compute each metric for both halves, and measure the correlation. Higher r means the metric is measuring something stable about a QB rather than random variation.

| Metric | Split-Half r | 95% CI | n |
|--------|-------------|--------|---|
| **cQB** | **0.470** | [0.372, 0.557] | 276 |
| ANY/A | 0.451 | [0.353, 0.538] | 286 |
| Passer Rating | 0.441 | [0.343, 0.530] | 286 |
| wPV+ | 0.439 | [0.340, 0.528] | 285 |
| EPA/play | 0.411 | [0.310, 0.503] | 286 |
| Our CPOE | 0.409 | [0.306, 0.503] | 276 |
| NFL CPOE | 0.300 | [0.190, 0.402] | 286 |

**cQB is the most stable QB metric tested**, with a split-half r of 0.470, exceeding EPA/play (0.411) by a meaningful margin. In plain language: if you measure cQB in weeks 1-9, it tells you more about what cQB will look like in weeks 10-18 than any other metric tested. That's the signature of a metric that's capturing genuine skill rather than situational noise.

The stability advantage varies by season. cQB's worst season was 2018 (r = 0.322), its best was 2022 (r = 0.626). EPA/play shows similar variance. The aggregate advantage holds across 9 seasons and 276 QB-seasons.

### Predictive Power

The strongest validation test: can first-half metrics predict second-half performance on a target the metric wasn't optimized for? We use first-half (weeks 1-8) values of each metric to predict second-half ANY/A (Adjusted Net Yards per Attempt) via simple linear regression.

| Predictor (Weeks 1-8) | R² → Second-Half ANY/A | p-value |
|------------------------|------------------------|---------|
| **wPV+** | **0.2084** | < 0.0001 |
| ANY/A | 0.2030 | < 0.0001 |
| **cQB** | **0.1985** | < 0.0001 |
| Passer Rating | 0.1936 | < 0.0001 |
| **EPA/play** | **0.1818** | < 0.0001 |
| CPOE (ours) | 0.1051 | < 0.0001 |
| CPOE (NFL) | 0.0884 | < 0.0001 |

**wPV+ is the single best predictor of second-half ANY/A** (R² = 0.2084), and cQB is second (R² = 0.1985). Both beat EPA/play (R² = 0.1818). This is the headline result: our metrics, measured in weeks 1-8, predict second-half performance better than EPA does.

wPV+ also leads in predicting second-half TD rate (R² = 0.0976) and second-half EPA/play (R² = 0.1654). The full predictive matrix is available in `output/validation/predictive_results.csv`.

![Predictive Heatmap](plots/predictive_heatmap.png)

### Year-over-Year Persistence

Year-over-year correlation measures whether a QB who is good in season N tends to be good in season N+1. This is the hardest test because NFL seasons are short (17 games) and year-over-year changes are real — coaching changes, scheme changes, injuries, roster turnover all drive legitimate shifts in QB performance.

| Metric | Year-over-Year r | 95% CI | n |
|--------|-----------------|--------|---|
| Passer Rating | 0.460 | [0.354, 0.555] | 237 |
| cQB | 0.431 | [0.321, 0.530] | 234 |
| ANY/A | 0.419 | [0.308, 0.518] | 237 |
| EPA/play | 0.416 | [0.305, 0.516] | 237 |
| Our CPOE | 0.413 | [0.301, 0.514] | 234 |
| wPV+ | 0.392 | [0.279, 0.495] | 237 |
| NFL CPOE | 0.354 | [0.237, 0.461] | 237 |

Passer rating leads on year-over-year persistence, which makes sense — it is heavily driven by completion percentage and interception rate, two of the most stable QB skills. cQB (0.431) and wPV+ (0.392) fall slightly short of their original target thresholds (0.45 and 0.42 respectively). We report this honestly rather than adjusting thresholds post-hoc.

Context matters here. NFL year-over-year correlations are inherently lower than MLB equivalents. A pitcher faces the same batters, throws from the same mound, and his defense changes minimally between seasons. A quarterback changes coordinators, loses receivers, gets a new offensive line, and adjusts to a different scheme. Correlations in the 0.39-0.46 range are consistent with the signal-to-noise environment of NFL quarterbacking. cQB at 0.431 is close to EPA (0.416) and within the range of other established metrics.

### Discrimination

Can the metrics tell good QBs from bad ones? We define three groups: elite (top-quartile by consensus), average starters (middle), and replacement-level (bottom-quartile). Cohen's d measures the separation between groups — values above 1.5 indicate strong discrimination.

| Metric | Elite Mean | Repl. Mean | Cohen's d (Elite vs. Repl.) |
|--------|-----------|------------|----------------------------|
| Passer Rating | 104.85 | 71.62 | 5.41 |
| ANY/A | 7.77 | 4.31 | 4.93 |
| **cQB** | **108.84** | **92.42** | **4.25** |
| **wPV+** | **105.13** | **94.21** | **4.23** |
| EPA/play | 0.232 | -0.128 | 3.83 |
| Our CPOE | 0.038 | -0.046 | 2.66 |
| NFL CPOE | 4.31 | -4.24 | 2.34 |

All metrics pass the discrimination threshold (d > 1.5) easily. Passer rating and ANY/A score highest because their scales naturally produce wider separation. Among the newer metrics, wPV+ (4.23) and cQB (4.25) both separate elite from replacement-level quarterbacks better than EPA/play (3.83). ANOVA F-statistics confirm the differences are highly significant across all metrics (all p < 10^-40).

![Discrimination Box Plots](plots/discrimination_boxplots.png)

### Summary Validation Table

| Test | wPV+ | cQB | EPA/play | Passer Rating | ANY/A |
|------|------|-----|----------|---------------|-------|
| Split-Half r | 0.439 | **0.470** | 0.411 | 0.441 | 0.451 |
| Year-over-Year r | 0.392 | 0.431 | 0.416 | **0.460** | 0.419 |
| Predictive R² (→ ANY/A) | **0.2084** | 0.1985 | 0.1818 | 0.1936 | 0.2030 |
| Cohen's d (Elite vs. Repl.) | 4.23 | 4.25 | 3.83 | **5.41** | 4.93 |

cQB leads on split-half stability. wPV+ leads on predictive power. Both beat EPA/play on the two tests that matter most for player evaluation — stability and prediction. Passer rating is surprisingly competitive on year-over-year persistence and discrimination, but its inability to capture scheme effects and its well-known ceiling (perfect games get 158.3 regardless of actual dominance) limit its utility.

The metrics are not dominant across every dimension, and we don't claim they are. They provide incremental-but-meaningful improvements over EPA in the areas most relevant to player evaluation: identifying true talent (stability) and predicting future performance (predictive power).

## Limitations and Future Work

### What's Missing

**The pressure adjustment gap.** The single biggest improvement opportunity. Without PFF's play-level pressure data, our pressure proxy (sack or QB hit) captures roughly 60% of actual pressures. This means cQB still partially conflates offensive line quality with quarterback quality. Integrating PFF pressure rates would likely improve split-half stability by an additional 0.02-0.05, based on analogous improvements seen in the full-vs-partial YAC stripping comparison.

**No receiver or rushing isolation.** wPV+ is a team/unit-level metric for non-passing plays. A receiver-facing wPV variant that weights targets by air yards, separation, and contested-catch rate is a natural extension, but it requires different isolation strategies and is deferred to v2.

**The xYAC model is simple.** Ridge regression with six features produces an R² of 0.015 — good enough for broad separation of QB-created vs. scheme-created YAC, but a more sophisticated model (XGBoost, including route depth and receiver separation if Next Gen Stats data becomes available) could sharpen the isolation.

**Sample size constraints.** An NFL season gives a starting QB roughly 500-600 dropbacks. An MLB starter gets 600+ plate appearances. But each plate appearance is a single, clean interaction, while each NFL dropback is confounded by 21 other players. The effective information per play is lower in football, which means NFL metrics are inherently noisier than their baseball counterparts. This is a fundamental constraint, not a flaw in methodology.

**Year-over-year persistence remains the weakest validation dimension.** cQB (0.431) and wPV+ (0.392) narrowly miss their thresholds. Some of this is real — NFL QB performance genuinely shifts more year-over-year than MLB pitcher performance — but it also suggests room for improvement in the isolation models.

### v2 Roadmap

- **PFF integration:** Pressure rates, blocking grades, and pass-rush data for a proper pressure adjustment
- **Positional expansion:** Receiver wPV, rushing wPV, and positional WINS for non-QB positions
- **Bayesian shrinkage:** Shrink low-sample QBs toward the mean more aggressively to reduce noise in mid-season leaderboards
- **Weekly rolling metrics:** Game-by-game cQB with appropriate regression to the mean
- **Ensemble composites:** Combining cQB with PFF grades and EPA into a consensus rating
- **Improved xYAC:** Route depth, receiver separation, and tree-based models for sharper YAC partitioning

## Appendix: Technical Details

### A. Complete Weight Table with Standard Deviations

| Bucket | Raw Weight | Std Dev | n | Sufficient Sample | Normalized | Scale Factor |
|--------|-----------|---------|---|-------------------|------------|--------------|
| TD_DEEP | 7.000 | 0.000 | 1,658 | Yes | 0.8177 | 0.1168 |
| TD_SHORT | 7.000 | 0.000 | 2,587 | Yes | 0.8177 | 0.1168 |
| RUSH_LONG | 4.215 | 3.141 | 11,097 | Yes | 0.4924 | 0.1168 |
| DEEP_COMP | 3.829 | 3.054 | 5,893 | Yes | 0.4473 | 0.1168 |
| MED_COMP | 3.260 | 3.149 | 16,058 | Yes | 0.3809 | 0.1168 |
| RUSH_MED | 2.958 | 3.154 | 20,755 | Yes | 0.3456 | 0.1168 |
| SCRAMBLE_POS | 2.956 | 3.118 | 5,011 | Yes | 0.3454 | 0.1168 |
| SHORT_COMP | 2.741 | 3.108 | 35,309 | Yes | 0.3202 | 0.1168 |
| RUSH_SHORT | 2.564 | 3.070 | 36,422 | Yes | 0.2995 | 0.1168 |
| INCOMP | 1.908 | 2.796 | 27,693 | Yes | 0.2229 | 0.1168 |
| THROWAWAY | 1.836 | 2.780 | 3,887 | Yes | 0.2144 | 0.1168 |
| SCRAMBLE_NEG | 1.750 | 3.500 | 4 | No | 0.2044 | 0.1168 |
| SACK_HALF | 1.051 | 2.211 | 6,269 | Yes | 0.1228 | 0.1168 |
| FUMBLE | -0.509 | 1.819 | 1,278 | Yes | -0.0595 | 0.1168 |
| INT | -0.621 | 1.991 | 2,163 | Yes | -0.0726 | 0.1168 |

Calibration window: 2016-2024 (9 seasons). Minimum bucket sample: 100 plays. Scale factor derives from target league-mean wPV of 0.320.

### B. CPOE Model Details

**Model type:** Logistic regression (regularization C = 1.0)

**Features:**
- `air_yards` (float)
- `air_yards_squared` (float)
- `pass_location` (categorical: left / middle / right)
- `under_pressure` (binary)
- `qb_hit` (binary)
- `is_play_action` (binary)
- `down` (categorical: 1-4)

**Cross-validation metrics (5-fold, stratified by season):**
- Brier score: 0.2058
- Log loss: 0.6005
- AUC: 0.6813

**Holdout metrics (2024 season):**
- Brier score: 0.2016
- Log loss: 0.5913
- AUC: 0.6926

**Calibration table (2024 holdout):**

| Predicted Bin | n | Predicted Mean | Actual Rate |
|---------------|---|---------------|-------------|
| 0.0 - 0.1 | 5 | 0.091 | 0.200 |
| 0.1 - 0.2 | 146 | 0.156 | 0.212 |
| 0.2 - 0.3 | 467 | 0.259 | 0.291 |
| 0.3 - 0.4 | 930 | 0.352 | 0.373 |
| 0.4 - 0.5 | 1,360 | 0.453 | 0.396 |
| 0.5 - 0.6 | 2,440 | 0.553 | 0.533 |
| 0.6 - 0.7 | 4,331 | 0.658 | 0.645 |
| 0.7 - 0.8 | 6,811 | 0.747 | 0.786 |
| 0.8 - 0.9 | 2,012 | 0.825 | 0.813 |

The model slightly under-predicts completion rates in the 0.7-0.8 bin and over-predicts in the 0.4-0.5 bin. Overall calibration is reasonable for a simple logistic model without receiver separation or route depth features.

### C. xYAC Model Details

**Model type:** Ridge regression (alpha = 1.0)

**Features:**
- `air_yards` (float)
- `air_yards_squared` (float)
- `pass_location` (categorical)
- `down` (categorical)
- `ydstogo` (float)
- `shotgun` (binary)

**Cross-validation metrics (5-fold):**
- R²: 0.0150 (std: 0.0017)
- MAE: 3.882 yards (std: 0.040)

**Holdout metrics (2024 season):**
- R²: 0.0120
- MAE: 3.844 yards
- Training samples: 73,081
- Holdout samples: 8,963

The low R² is expected and acceptable. YAC is inherently noisy at the play level — it depends on tackle-breaking ability, blocking downfield, and field position, none of which our features capture. The model's purpose is to establish a baseline expectation, not to predict individual plays precisely.

### D. Opponent Adjustment Model

**Method:** Ridge regression with simultaneous QB and defense estimation

**2024 season model:**
- Alpha: 100.0
- R²: 0.0091
- Home advantage coefficient: 0.000401
- Number of plays: 17,063
- Number of QBs: 44
- Number of defenses: 32

The low R² is inherent to play-level modeling — individual plays are extremely noisy, and the QB/defense effects explain only a small fraction of that variance. The value of the model is in the coefficients (QB and defense ratings), not in play-level prediction.

**Sensitivity to alpha:** The ridge alpha of 100 provides heavy regularization, shrinking all ratings toward the mean. This is intentional — with 17 games per team and substantial noise, we prefer conservative estimates over extreme ones. Lower alphas produce wider rating spreads but are more susceptible to small-sample artifacts.

### E. Replacement Level Calibration

**Method:** Dropback threshold (max 200 dropbacks per season, min 30)

| Parameter | Value |
|-----------|-------|
| Replacement cQB | 94.5 |
| Replacement cQB std | 3.8 |
| Replacement wPV+ | 95.8 |
| Qualifying seasons | 11 |

The replacement pool includes low-volume QBs across all seasons — emergency starters, late-season roster shuffles, and backup-quality players pressed into starting duty. The threshold of 200 maximum dropbacks filters out established starters who had shortened seasons due to injury but are not actually replacement-level talent.

### F. Points-Per-Win Derivation

The configured value is 22.5 points per marginal win, derived from Pythagorean expectation applied to historical NFL data. The empirical derivation uses seasons 2016-2024 and flags deviations greater than 15% from the default.

### G. Codebase

Source code: `github.com/[username]/gridiron-metrics`

The pipeline is fully reproducible from raw nflverse play-by-play data:

```bash
# Full pipeline: ingest, clean, engineer, calibrate, compute, export
python scripts/run_pipeline.py --seasons 2016-2024 --tier 2

# With validation
python scripts/run_pipeline.py --seasons 2016-2024 --tier 2 --validate

# Validation only (uses previously computed metrics)
python scripts/run_pipeline.py --validate-only
```

Data source: [nflverse](https://github.com/nflverse/nflverse-data) play-by-play via `nfl_data_py`. No proprietary data is required for the base pipeline.
