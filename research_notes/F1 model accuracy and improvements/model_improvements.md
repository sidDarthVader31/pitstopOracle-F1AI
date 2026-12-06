# F1 race-outcome model: techniques and data sources for improvement

Research date: 2026-11-21. Baseline being improved: post-quali HistGradientBoosting pace model plus team DNF prior plus Plackett-Luce (Gumbel) simulator; post-quali winner hit about 60%, log-loss 1.155 vs grid baseline 1.488, about 0.1 log-loss behind betting markets.

Note on evidence quality: published F1-specific *forecasting* evidence is thin. Most academic work is explanatory (variance decomposition) rather than out-of-sample forecasting, and many accuracy claims come from student projects or GitHub READMEs with no proper benchmark. Where a claim is unverified, it is flagged.

## 1. Practice-session data (FP2 long runs, tyre degradation, short-run pace)

### Takeaway
Practice positions carry real but much weaker signal than qualifying, and raw practice laps are mostly noise. The value lies in carefully filtered, fuel-corrected long-run pace, especially for race pace that qualifying misses. No controlled public study shows how much it adds to a post-quali model, so it has to be tested by ablation.

### Cited Findings
- A study of 2006–2023 F1 (about 7,800 driver-weekends, sprint weekends excluded) found Spearman rho with finishing position of 0.763 for qualifying, 0.748 for start grid, 0.676 for FP3, 0.674 for FP2 and 0.629 for FP1 (2010–2023). — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)
- In the same study's ordinal logistic regression, qualifying position had a standardised beta of 1.558 vs 0.368 for FP2 and 0.379 for FP3, so practice positions stayed significant (p<0.001) even with qualifying included. Practice and qualifying were highly collinear (VIF about 8–12), and overall fit was weak (McFadden R² 0.0166). — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)
- Note: that study used practice *classification position* (fastest lap), not long-run pace, so it understates what filtered race-sim data could add. — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1) (inference from its variable list)
- Journalists' standard long-run method: subtract an assumed fuel-burn effect (about 2 kg less fuel per lap) from each lap time and read the remaining trend as "apparent degradation". They warn it is "not an exact science" because drivers manage tyres. — [The Race, Saudi GP 2025 FP analysis](https://www.the-race.com/formula-1/saudi-gp-friday-practice-analysis-2025-mclaren.md)
- Example magnitude: one car showed 0.076s total apparent deg over a 7-lap FP2 run vs 1.25s for a rival, a large race-pace differentiator invisible in qualifying. — [The Race, Saudi GP 2025](https://www.the-race.com/formula-1/saudi-gp-friday-practice-analysis-2025-mclaren.md)
- Adjusting long runs for compound and stint length changes the rankings, so raw averages mislead. — [Motorsport.com, Japan long-run analysis](https://www.motorsport.com/f1/news/long-runs-analysis-is-mercedes-sandbagging-in-japan/10808579/)
- Run length and compound differ by driver (e.g. a 4-lap run vs a 7-lap run), and traffic can cost about half a second, so these need controlling. — [The Race, Barcelona long-run analysis](https://www.the-race.com/formula-1/is-mclarens-return-to-form-real-barcelona-f1-long-run-analysis.md); [The Race, Suzuka](https://www.the-race.com/formula-1/how-close-mclaren-really-looks-to-mercedes-at-suzuka.md)
- A student project on the 2026 Baku GP found only 183 of 1,367 practice laps were usable clean long-run laps after removing in/out laps, yellow-flag laps and battery-management laps. It concluded that raw practice times "mostly" capture noise. (Unreviewed source, but a useful order of magnitude.) — [search result summary, LinkedIn project post](https://tr.linkedin.com/in/elif-guven-48a413346)
- FastF1 tooling: `Laps.pick_quicklaps()` (default 107% of fastest), `pick_wo_box()` (drops in/out laps), `pick_accurate()`, plus the `Stint`, `Compound` and `TyreLife` columns, are the standard filters for pace work. FastF1's own "Team Pace Comparison" example ranks teams on race pace using quick laps. — [FastF1 Laps API](https://docs.fastf1.dev/api_reference/api_autogen/fastf1.core.Laps.html); [FastF1 team pace example](https://docs.fastf1.dev/gen_modules/examples_gallery/results_strategy/plot_team_pace_ranking.html); [FastF1 data-analysis guide (mirror)](https://mintlify.com/theOehrly/Fast-F1/guides/data-analysis)
- AWS ML Solutions Lab built a model with F1 that predicts qualifying from practice. It modelled the gap between the fastest practice lap and the qualifying lap with a hierarchical Bayesian model (to handle noisy lap times) and treated wet sessions as outliers. (Details from search snippet only; the article body could not be fetched.) — [AWS ML blog](https://aws.amazon.com/blogs/machine-learning/predicting-qualification-ranking-based-on-practice-session-performance-for-formula-1-grand-prix)

### Inferences
- Recommended extraction recipe (OpenF1 `laps` + `stints`, or FastF1):
  1. Take FP2 (FP1 on sprint weekends, the only practice session) laps.
  2. Drop in/out laps, laps over about 107% of the session best, laps with yellow/SC/red flags (OpenF1 `race_control`), and laps with large sector outliers (traffic).
  3. Define a long run as at least 5 consecutive clean laps on one compound in one stint.
  4. Fuel-correct each lap by about 0.03–0.035 s per lap of fuel burned. This is the common rule of thumb; validate per track from your own race data rather than trusting a constant.
  5. Fit, per driver-stint, `laptime ~ a + b*TyreLife` (robust/Huber regression). Here `a` is the stint's base pace and `b` its degradation slope.
  6. Pool stints into a team-level race pace with a mixed model: `laptime ~ compound + tyre_life*compound + track_evolution(session_minute) + (1|team) + (1|driver)`. Express the team effect as % gap to the session-best team, to match the existing quali-gap features.
  7. Shrink team pace toward the quali-based car rating when there is little long-run data (few laps means a wide posterior).
- Short-run pace (best FP lap gap %) is largely redundant after qualifying. Its main value is pre-quali (the pre-lock snapshot) and as a sanity check.
- Likely benefit: biggest at tracks where race pace and one-lap pace diverge (high-deg tracks) and for midfield order. A smaller effect on winner prediction, where the quali gap already dominates. Effort: medium (about 1–2 weeks), because data cleaning is the hard part.
- Expected power-unit effects in 2026 (energy management, "battery-management laps") make long-run lap times noisier, so the filtering in step 2 matters more under the new rules.

### Gaps
- No published ablation quantifies the log-loss gain from long-run features on top of qualifying. The project must measure it with walk-forward backtests (2022–2026).
- I could not verify a published fuel-effect constant for 2026 cars (the cars are lighter and fuel loads differ). Estimate it empirically.
- The AWS article body could not be fetched, so its accuracy numbers are unknown.

## 2. Rating systems: Bayesian hierarchical, Elo/TrueSkill, Plackett-Luce fitted directly

### Takeaway
The strongest evidence-backed upgrade is a time-weighted Plackett-Luce / rank-ordered logit model with separate car and driver effects. It is the same family as the existing simulator, so the pace model and the simulator become one consistent likelihood rather than a regressor plus a separately tuned temperature. Henderson & Kirrane found such models competitive with bookmaker odds.

### Cited Findings
- van Kesteren & Bergkamp (JQAS 2023) model finishing order with a Bayesian multilevel rank-ordered logit. Latent ability = long-run driver skill + driver seasonal form + long-run constructor advantage + constructor seasonal form, all zero-mean normal random effects. Coefficients are log-odds of beating rivals, "similar to Elo". — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/); [arXiv 2203.08489](https://arxiv.org/abs/2203.08489v2)
- Constructors explain about 88% of variance in results (89% CI about 0.78–0.95). Constructor SD is 1.63 vs driver SD 0.54. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/)
- Seasonal form as independent yearly deviations performed about the same as AR(1), and much better than an intercept-plus-slope trend. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/)
- Wet-race driver random slopes and street-circuit slopes were tested and did not beat the base model on LOO. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/)
- They dropped non-finishers (590 of 3,267 rows), and results were "somewhat sensitive" to that choice. The model underestimated top finishers and overestimated bottom finishers in 2021. The authors say it is not designed for forecasting because season effects are unknown in advance. It was fitted in Stan with default priors, and code and data are public. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/)
- Henderson & Kirrane (Bayesian Analysis 2018) compared truncated and time-weighted Plackett-Luce models for forecasting the 2010–2013 seasons with a Gibbs sampler. Down-weighting past results improved forecasts, and some models were competitive with bookmaker-implied forecasts. — [Project Euclid abstract](https://projecteuclid.org/euclid.ba/1488250819)
- Extended/reverse Plackett-Luce (ranking from the back) fitted the 2018/19 season better than standard PL. — [arXiv 2002.05953](https://arxiv.org/pdf/2002.05953)
- A generalised Elo system for multi-competitor races has demonstrated predictive power on F1 data. — [Generalizing Elo (York)](https://www-users.york.ac.uk/~bp787/Generalizing_Elo_arxiv.pdf)
- RAPM-style time-decayed ridge regression (2014–2024) attributes 64% of outcome variance to constructors, with the constructor share lower in qualifying. — [arXiv 2508.00200](https://arxiv.org/abs/2508.00200)
- The exponential-times model (P(win) = λ_j/Σλ, which is Plackett-Luce for the winner) has closed-form win probabilities and is easy to calibrate to odds. It was not validated out of sample. — [arXiv 2312.14637](https://arxiv.org/html/2312.14637v2)

### Inferences
- Concrete proposal: fit a *dynamic* PL / rank-ordered logit with strength = car_t + driver_t + β·features (grid, circuit-type interactions). car_t and driver_t follow random walks (state-space) or EWMA-like time weights. The car component resets with a weak prior at regulation changes, and the driver component carries over.
- Fit with PyMC/NumPyro or Stan (Bayesian), or by maximum likelihood with L2 penalty (e.g. `choix`, or a custom PyTorch PL loss, about 50 lines). Use truncated or top-k PL (Henderson & Kirrane) so the lower midfield order, which is noisy, does not dominate.
- Handle DNFs explicitly. Either keep the separate DNF model and treat non-finishers as unranked in PL (partial rankings), or rank DNFs last with a separate hazard. Do not silently drop them, since van Kesteren found sensitivity.
- Benefits: (a) native probabilities and no separate temperature, (b) posterior uncertainty, which naturally tempers overconfident favourites when few 2026 races exist, (c) interpretable driver vs car ratings for the product.
- Use as an ensemble member first (see section 3) rather than replacing the GBM outright. Effort: medium (1–2 weeks for an MLE version, 2–3 for full Bayesian).
- TrueSkill/Elo: cheap and online, but a well-tuned time-weighted PL is the principled version of the same idea. Treat them as a feature generator rather than a final model.

### Gaps
- I could not access Henderson & Kirrane's full text, so their exact scoring numbers (log score vs bookmakers) are unverified.
- No public head-to-head of PL vs gradient boosting on modern F1 data was found.

## 3. Learning-to-rank, ordinal and direct probability models, ensembling

### Takeaway
LambdaMART/pairwise ranking objectives treat each race as a query group and optimise ordering directly, but they output scores, not probabilities. They would still need the PL temperature step. No F1-specific evidence was found that they beat regression. A small ensemble (GBM + PL ratings + market-free baseline) averaged in log-probability space is the most reliable low-risk gain.

### Cited Findings
- XGBoost `rank:pairwise` is RankNet loss with no pair-weight scaling. `rank:ndcg` (the default) is LambdaMART. Both are appropriate for graded relevance such as finishing position, with data grouped by query (here, by race). — [XGBoost learning-to-rank docs](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html)
- Ordinal (proportional-odds) logistic regression has been used for F1 finishing position, but with weak fit using positions-only inputs. — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)
- An ensemble of SVM, gradient boosting and random forest for F1 classification found telemetry inputs significantly improved prediction quality. A related telemetry paper reported 80.22% validation accuracy, though the task definition is unclear. — [Krzysztoń & Smołka, JCSI](https://ph.pollub.pl/index.php/jcsi/article/download/8462/5371/41814)
- I found no source applying LambdaMART/rank:pairwise to F1 with a reported benchmark. — [XGBoost docs search](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) (absence noted)

### Inferences
- Try LightGBM `lambdarank` or XGBoost `rank:pairwise` with relevance = (21 − position), including DNFs as lowest relevance. Feed its scores into the existing Gumbel-PL simulator and refit temperature. Cheap: 1–3 days using the current feature matrix.
- Direct multiclass "win / podium / points" classifiers (one per target) can be well-calibrated for specific markets. Inconsistency across targets is the downside. The simulator approach keeps them coherent.
- Ensemble: average the PL strengths (log-scale) of GBM, PL-ratings and LTR. Weight by out-of-sample log-loss using rolling-origin cross-validation. The trees-trained-only-on-finishers choice also biases the GBM, so an LTR including all starters is a useful diversity source.
- Evaluate with a walk-forward per-race backtest on log-loss of the actual winner, ranked probability score for full order, and podium Brier. Avoid random K-fold (leakage across a season).

### Gaps
- No public benchmark exists for LTR vs regression on F1.

## 4. Betting odds: feature, prior or benchmark (and ethics)

### Takeaway
Markets are the right benchmark, since PL-style models have been shown to approach them. Using odds as an input would make the product a market echo and depends on data that is hard to source for free. For a no-betting fantasy/analytics product, keep odds as an offline benchmark only, if at all.

### Cited Findings
- Time-weighted PL models have been "competitive with" bookmaker-implied forecasts for 2010–2013 F1. — [Project Euclid](https://projecteuclid.org/euclid.ba/1488250819)
- Odds can be converted to implied probabilities, renormalised to remove the overround, and used to back out per-car strengths. The example uses bet365 odds for the 2023 Qatar GP. — [arXiv 2312.14637](https://arxiv.org/html/2312.14637v2)
- The favourite-longshot bias (favourites under-priced relative to longshots) is the most widely documented betting-market inefficiency across sports. No F1-specific study was found. — [Karl Whelan lecture notes](https://www.karlwhelan.com/Teaching/BettingMarkets/10.EfficienciesandFavourite-LongshotBias.pdf); [UCD WP24_03](https://www.ucd.ie/economics/t4media/WP24_03.pdf)

### Inferences
- When benchmarking, remove the overround with the Shin or power method rather than proportional normalisation. Proportional normalisation leaves the favourite-longshot bias in and makes the market look worse on favourites.
- The project's "overconfident favourites" history is the opposite direction to the classic bias. Markets themselves tend to *under*-price favourites, so matching the market on favourites is a sensible calibration target.
- Ethics and positioning: using odds as features inside a product that says "no betting" sends a mixed signal and creates licensing/ToS risk with bookmaker data. Keep any odds comparison internal (model QA), not user-facing.

### Gaps
- No free, licensed historical F1 odds source was verified. Any odds dataset would need ToS checking.
- No F1-specific favourite-longshot study was found.

## 5. Weather, tyres, track evolution, strategy, safety car, first lap, grid penalties

### Takeaway
Weather (rain) is the main high-variance regime and is worth an explicit feature or regime flag (Open-Meteo forecast at lock time). Safety-car, first-lap and strategy effects are best modelled in the simulator as noise and variance adjustments rather than as point features. Grid penalties are already captured if the model uses the official starting grid.

### Cited Findings
- van Kesteren & Bergkamp's wet-race random slopes did not improve LOO over the base model (2014–2021). Wet skill is hard to estimate from few wet races. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/)
- AWS/F1 treated wet practice sessions as outliers when predicting qualifying. — [AWS ML blog](https://aws.amazon.com/blogs/machine-learning/predicting-qualification-ranking-based-on-practice-session-performance-for-formula-1-grand-prix)
- Grid → finish correlation is weaker toward the back, which the authors attribute to first-corner incidents, DRS dynamics and reliability. — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)
- The official start grid (after penalties) has slightly *lower* correlation with finish (rho 0.748) than qualifying position (0.763). A penalised fast car recovers, so qualifying pace and grid should both be features. The project already does this. — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)

### Inferences
- Rain: add `rain_prob_at_race_start` (Open-Meteo hourly forecast at lock time) and a wet flag in training (from OpenF1 `weather` rainfall or intermediate/wet tyre use). In the simulator, raise PL temperature (more randomness) and DNF rate when the wet probability is high, rather than learning driver wet-skill (too few samples).
- Safety car: keep per-circuit SC rates and use them to scale temperature per race. High-SC tracks compress gaps and increase randomness.
- First lap: model a per-race "lap-1 chaos" term that adds extra Gumbel noise to drivers starting P6–P15 (the midfield pack), scaled by circuit first-corner incident rate (derivable from Jolpica/OpenF1 position changes on lap 1).
- Tyre allocation and compound choice: low value pre-race with free data. Pirelli's compound nomination per race is a circuit trait already proxied by deg.
- Pit strategy: undercut/overcut power is circuit-specific. It is already partly in "how much grid matters". A full strategy simulator is high effort and low expected gain for a small team.
- Track evolution: matters mainly for interpreting practice (session-minute term in the long-run model, section 1).

### Gaps
- No quantified evidence was found on how much rain forecasts improve F1 log-loss.
- No public first-lap incident model was found.

## 6. Calibration (favourites, per stage)

### Takeaway
Calibrate per stage (pre-lock and post-quali) and specifically on the favourite's probability. A Bayesian or shrunk model plus a small post-hoc temperature or isotonic correction on win probability is standard practice. With about 100 races per era, prefer one- or two-parameter fixes over isotonic.

### Cited Findings
- van Kesteren's model systematically underestimated top finishers and overestimated bottom finishers in posterior checks, showing that shrinkage-based models can err *under*-confident at the top, which is the opposite of the project's issue. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/)
- Time-weighting (down-weighting old results) improved PL forecasts. — [Project Euclid](https://projecteuclid.org/euclid.ba/1488250819)

### Inferences
- Fit temperature separately per stage (pre-lock, post-quali, sprint). Optionally make it a function of the favourite's quali gap (two parameters, e.g. T = T0 + T1·gap) to fix "overconfident favourites" directly.
- Isotonic regression needs hundreds of positive events per bin. With about 100 races there are about 100 winners, so use Platt-style or beta calibration on log-odds of win probability instead, and check with reliability diagrams pooled across 2022–2026.
- Always evaluate calibration out of sample (rolling origin). The current temperature is already fitted this way, so keep that discipline for any new parameters.

### Gaps
- No F1-specific calibration study was found. These recommendations are general forecasting practice.

## 7. Regulation resets and small samples

### Takeaway
Treat each car rating as a time series that resets to a weak prior at regulation changes. Keep driver ratings, and use hierarchical shrinkage so early-season 2026 estimates borrow strength.

### Cited Findings
- Constructor effects dominate variance (about 88%; 64% in a ridge/RAPM analysis), so resets mainly hit the car component. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/); [arXiv 2508.00200](https://arxiv.org/abs/2508.00200)
- Era matters: the start-to-finish correlation differed by period (rho 0.589 in 2006–08, 0.745 in 2009–13, 0.777 in 2014–22). The grid's importance shifts with regulations. — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)
- Down-weighting the past helps PL forecasting. — [Project Euclid](https://projecteuclid.org/euclid.ba/1488250819)

### Inferences
- At a reset, set the car prior mean to a blend of last-era rating and zero (e.g. 30/70), with a large variance. Let the posterior learn fast (larger process noise for the first N races). Pre-season testing long runs (also available in FastF1/OpenF1) can inform the prior.
- Keep the 6x recency weights as a hyperparameter tuned by backtest, not fixed. Also tune era-interaction terms such as `grid × era` for the grid's predictive weight.

### Gaps
- No published study on F1 transfer across regulation eras was found.

## 8. Public F1 ML projects: reported accuracy and important features

### Takeaway
Public projects consistently find grid/qualifying, team strength and recent form to be the top features. Reported accuracies (about 78–80%) are mostly unverified, use different targets and often leak information. A post-quali winner hit of about 60% with proper log-loss evaluation is a credible result.

### Cited Findings
- A GitHub project's docs claim about 78–80% winner-prediction test accuracy. This is unreviewed and the evaluation is unclear. — [Mintlify project docs](https://mintlify.com/TomandJerry0811/Formula-1-prediction/resources/model-performance)
- A 2026 Japanese GP prediction blog reports MAE 2.39 positions (leave-one-out), using practice-derived car-pace features among others. — [Nina's F1 predictions](https://nina-coder.github.io/f1-predictions/)
- Telemetry inputs improved an ensemble classifier (80.22% validation accuracy). — [JCSI](https://ph.pollub.pl/index.php/jcsi/article/download/8462/5371/41814)
- A University of Twente thesis compares feature importance vs feature selection for F1 standings (RMSE target). — [Twente essay](https://essay.utwente.nl/101020/)
- A GWU project predicted winners and podiums and reported 2021 betting results. — [GWU presentation](https://datasci.columbian.gwu.edu/sites/g/files/zaxdzs4746/files/2023-02/f1-final-presentation.pdf)
- PCA on 21 race features found 4 components explain about 70% of variance, with car features driving points. — [Springer chapter](https://link.springer.com/chapter/10.1007/978-3-031-26438-2_11)
- A Wharton Sports Analytics submission on F1 prediction exists, but its content could not be extracted. — [WSA PDF](https://wsb.wharton.upenn.edu/wp-content/uploads/2025/12/WEISSBOCK_WSA_F1-Submission.pdf)

### Inferences
- Most "accuracy %" claims are not comparable to log-loss vs market. The project's evaluation (out-of-sample log-loss vs grid baseline and market) is stricter than almost all public work.

### Gaps
- No public project with a market-benchmarked log-loss was found to compare against.

## 9. Prioritised improvement list (synthesis)

### Takeaway
Rank by expected gain per effort: (1) per-stage and favourite-aware calibration, (2) FP2 long-run pace features, (3) time-weighted car+driver Plackett-Luce ratings as an ensemble member, (4) rain and chaos variance in the simulator, (5) LTR experiment, (6) a market benchmark with de-biased odds, offline only.

### Cited Findings
- Basis for each item is cited in sections 1–8 above: practice signal ([arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)), PL competitiveness with bookmakers ([Project Euclid](https://projecteuclid.org/euclid.ba/1488250819)), car/driver decomposition ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10660124/)), LTR objectives ([XGBoost docs](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html)).

### Inferences
| # | Improvement | Evidence strength | Data | Effort |
|---|---|---|---|---|
| 1 | Per-stage temperature, plus temperature as a function of the favourite's gap; beta/Platt calibration on win probability | General practice; directly targets the known overconfidence | Existing backtests | 1–3 days |
| 2 | FP2 long-run pace and deg features (fuel-corrected, mixed-model team pace, shrunk to quali car rating); FP1 on sprint weekends | Moderate: practice is significant beyond quali, but raw laps are noisy | OpenF1 laps/stints/race_control or FastF1 | 1–2 weeks |
| 3 | Time-weighted Plackett-Luce with car + driver effects, car reset at regulation changes, DNFs as partial rankings; ensemble with GBM | Strong family evidence (competitive with bookmakers 2010–13) | Jolpica results (already held) | 1–3 weeks |
| 4 | Rain probability (Open-Meteo) and SC/lap-1 chaos raising simulator temperature and DNF rate per race | Weak/indirect | Open-Meteo, OpenF1 weather, Jolpica lap 1 | 3–5 days |
| 5 | LightGBM lambdarank / XGBoost rank:pairwise including DNFs, fed into the PL simulator | No F1 evidence; cheap test | Existing features | 1–3 days |
| 6 | Sprint stage: use sprint-quali gap plus FP1 long runs; separate temperature | Weak (small sample) | OpenF1 | 2–4 days |
| 7 | Offline market benchmark with Shin/power de-vig; never a feature in product | Benchmark only | Odds source (ToS check) | 2–3 days |

- Ship each change only if walk-forward log-loss (2023–2026, per stage) improves. With about 100 races, require consistent gains across seasons, not one lucky season.

### Gaps
- Effect sizes per item are unknown until backtested. The ranking reflects evidence quality and effort, not measured gains.
