# How accurate is the F1 betting market? ("The betting standard" as a benchmark)

Research date: 2026-11-21. Scope: bookmaker and exchange accuracy on F1 race-winner markets, and how to benchmark an ML model against them. Internal repo files are cited as local paths. Everything else is cited by URL. Unverified items are flagged.

**Headline:** I found **no peer-reviewed study and no public quant analysis that measures F1 betting-market accuracy (log-loss, Brier, RPS or calibration)**. The best F1 market-accuracy numbers available are the project's own Polymarket benchmark (`ml/reports/MARKET_BENCHMARK.md`). On 50 races from 2024 R16 to 2026 R19, the de-margined market scores **post-quali winner log-loss 1.172** (Brier 0.0287), and its favourite won 52%. **Pre-FP1 it scores 1.735**, with the favourite winning 33%. The general sports-betting literature consistently finds closing de-vigged prices very hard to beat on proper scoring rules.

---

## 1. How often does the betting favourite win? How often does the pole sitter win?

### Takeaway
The pole sitter won 58% of F1 races in 2022–2026: 65 of 112, using the starting grid from the repo's own results data. That swings from about 45% (2022, 2024) to 67–70% (2025, 2026), against about 42% all-time. No public source gives a season-by-season "betting favourite won" rate. The only F1 figure is internal: on 50 Polymarket races (2024–26), the post-quali favourite won 52% and the pre-FP1 favourite 33%.

### Cited Findings
- **Pole-to-win by season, computed from the project's results data** (winner's `grid` = 1). Caveat: this is the *starting* grid after penalties, which is not always the qualifying pole sitter. Source: `ml/data/raw/results.parquet` (local, computed 2026-11-21).

  | Season | Races | Won from P1 | % | Won from front row | Won from top 3 |
  |---|---:|---:|---:|---:|---:|
  | 2022 | 22 | 10 | 45.5% | 68.2% | 81.8% |
  | 2023 | 22 | 14 | 63.6% | 77.3% | 86.4% |
  | 2024 | 24 | 11 | 45.8% | 75.0% | 83.3% |
  | 2025 | 24 | 16 | 66.7% | 83.3% | 95.8% |
  | 2026 (R1–R20) | 20 | 14 | 70.0% | 90.0% | 90.0% |
  | **2022–2026** | **112** | **65** | **58.0%** | 78.6% | 87.5% |

- Cross-check: 2025 was at 14 of 20 races won from pole (70%) with four races left. The lowest rate in that article's sample was 2019, at 38%. — [Motorsport.com](https://www.motorsport.com/f1/news/pole-position-has-been-vital-in-f1-2025-but-will-it-be-key-to-the-title/10773384/). This is consistent with the local 16/24 for the full 2025 season.
- All-time, about 42% of championship races since 1950 were won from pole. The rate was above 50% in the Mercedes era (2014–2020) and "closer to 50%" in 2024. The first four races of 2026 were 100%. — [F1 Chronicle](https://f1chronicle.com/how-often-does-the-pole-sitter-win-in-f1)
- Pole conversion varies by circuit: Barcelona about 74%, Singapore about 67%, Monaco about 43%, Monza and Silverstone about 35% each (all-time). — [F1 Chronicle](https://f1chronicle.com/how-often-does-the-pole-sitter-win-in-f1)
- One independent project's count: the pole sitter won 51/92 races in 2022–2025 (55.4%), 16/24 in 2025 and 12/17 in 2026 R1–17. — [codyk2/f1-winner-predictor](https://github.com/codyk2/f1-winner-predictor)
- **Market favourite win rate (internal, Polymarket, 2024 Italian GP to 2026 Mexico City GP).** — `ml/reports/MARKET_BENCHMARK.md` (generated 2026-11-10 11:15 IST, 05:45 UTC)
  - Post-quali, 5 minutes before the race (50 races): market top pick won **52.0%**, against **62.0%** for the grid's P1 on the same races.
  - Pre-FP1 (48 races): market top pick won **33.3%**.
- A betting guide claims the pole sitter won "roughly 40–45%" over the past five seasons. — [F1 Betting Hub](https://f1bettinghub.com/articles/f1-race-winner-betting/). The local data contradicts this for 2022–2026 (58%), so treat it as unreliable.
- Horse-racing reference point, not F1: UK favourites win about 34% (18,925 races). — [OddsLens](https://www.oddslens.ai/articles/do-favourites-make-money)

### Inferences
- **Top-pick hit rate is a weak benchmark.** In the internal sample the market "lost" to the grid on hit rate (52% vs 62%) yet beat it heavily on log-loss (1.172 vs 1.563). When the pole sitter is usually the favourite, hit rate mostly measures how dominant the season was. The ~60% winner hit rate is therefore roughly what "back the pole sitter" achieves in 2023, 2025 and 2026, and is not by itself evidence of skill.
- Season mix matters a lot. 2025 and 2026 were high-conversion seasons, so any benchmark window weighted toward them flatters every forecaster's log-loss. The internal market scores 0.995 in 2025 but 1.698 in 2024 (8 races).

### Gaps
- No public source counts how often the bookmaker or exchange favourite won each season, for 2022–2026 or historically. Computing it needs historical closing odds (OddsPortal-type archives, Betfair historic data, or paid APIs), and the internal EXP-004 notes that OddsPortal terms forbid scraping.
- The qualifying-pole vs starting-grid-P1 distinction was not separated in the local computation.

---

## 2. Published measurements of F1 market accuracy and calibration (log-loss, Brier, RPS, favourite-longshot bias)

### Takeaway
I found no academic paper or credible quant analysis that scores F1 betting markets with proper scoring rules or tests F1 for favourite-longshot bias. Several targeted searches returned only general sports and horse-racing work. The most rigorous F1 market numbers available are the project's own Polymarket benchmark. Outside F1, the literature says de-vigged bookmaker forecasts are very hard to beat, and that favourite-longshot bias is common in multi-runner markets.

### Cited Findings
- **Internal Polymarket benchmark, winner market, same races as the model.** Source: `ml/reports/MARKET_BENCHMARK.md`, 2026-11-10.

  | Stage | Races | Market log-loss | Market Brier | Model log-loss | Grid / prior baseline | 50/50 blend |
  |---|---:|---:|---:|---:|---:|---:|
  | Post-quali (market 5 minutes before race) | 50 | **1.172** (power de-vig 1.169) | 0.0287 | 1.250 | grid 1.563 | 1.152 |
  | Pre-FP1 | 48 | **1.735** (power 1.730) | 0.0384 | 1.869 | prior form 2.327 | 1.729 |

  - Post-quali gap, model minus market: **+0.078** (95% bootstrap CI −0.100 to +0.275). The model was better in 25 of 50 races.
  - Pre-FP1 gap: **+0.134** (CI −0.106 to +0.378).
  - The 50/50 blend beats the market post-quali by −0.020 (CI −0.109 to +0.076), which is not significant.
  - Non-sprint weekends only: market **1.063**, model 1.097.
  - Market post-quali log-loss by season: 2024 1.698 (8 races), 2025 0.995 (23), 2026 1.165 (19).
- **The market's calibration in the same sample is good but imperfect.** Source: `ml/reports/MARKET_BENCHMARK.md`
  - The 50–100% bin (26 driver-races) predicted 0.588 and the driver won 0.692. The market was slightly *under*-confident on strong favourites.
  - The 35–50% bin predicted 0.411 and won 0.316.
  - Longshots at 5–10% predicted 0.070 and won 0.042.
  - Longshots at 0–2% (772 driver-races) predicted 0.003 and won 0.
  - This is a mild favourite-longshot pattern (longshots overpriced, favourites underpriced). The bins hold only 19–49 driver-races, so it is not statistically established.
- **Earlier version of the same experiment, with the older model:** model 1.485 vs market 1.172 post-quali (CI +0.108 to +0.509), model better in 16/50. In that version a 50/50 blend made the market worse (1.243). Its calibration table shows the market's above-50% favourites winning 69% and the model's 39%. — `docs/experiments/EXP-004-market-benchmark.md`
- **Favourite-longshot bias, general evidence (not F1).** Bettors overvalue longshots and undervalue favourites. — [Wikipedia: Favourite-longshot bias](https://en.wikipedia.org/wiki/Favourite-longshot_bias). The bias is verified across many bookmaker-set sports markets, but its pattern differs between markets. — [Academia.edu: Favourite-longshot bias, bookmaker margins and insider trading](https://www.academia.edu/16834446/The_Favourite_Longshot_Bias_Bookmaker_Margins_and_Insider_Trading_in_a_Variety_of_Betting_Markets)
- A favourite-longshot inefficiency can make efficiency tests wrongly accept efficiency. — [Hegarty & Whelan, UCD WP24_03](https://www.ucd.ie/economics/t4media/WP24_03.pdf)
- Exchanges show both weak- and strong-form efficiency in UK horse racing (Betfair time series). — [arXiv 2402.02623](https://arxiv.org/pdf/2402.02623)
- **Football analogue:** a recent study found no model improved on the de-vigged bookmaker forecast on any proper scoring rule. — Search-snippet summary of [arXiv 2604.17194](https://arxiv.org/pdf/2604.17194). Not fetched in full, so the exact claim is **unverified**.
- **Uses of F1 odds in academia (not efficiency tests):** a US broadcast-demand study uses implied probabilities from F1 betting odds as an outcome-uncertainty measure. — [Taylor & Francis, 2023](https://www.tandfonline.com/doi/full/10.1080/23750472.2023.2235348)
- A crypto-betting blog claims "88% alignment" between market prices and F1 winners. No method is given, so it is **unreliable**. — [Crypto Bets Guide](https://cryptobetsguide.com/formula-1-predictions/)

### Inferences
- The brief's figures map onto the internal benchmark as follows.
  - "Market about 1.17–1.29" corresponds to the post-quali market (1.17).
  - The "gap of about 0.12–0.14" matches the pre-FP1 gap (+0.134).
  - The current post-quali gap is about +0.08, with a CI that includes zero.
  - The model's 91-race figure of 1.155 is **not comparable** to the market's 1.172, because those are different race sets. Only the 50 overlapping races are a fair comparison.
- A realistic "market standard" on F1 winner log-loss is about **1.05–1.20 post-quali** and about **1.7 pre-weekend**, with big season-to-season variance (about 1.0 in dominant seasons, about 1.7 in open ones). With about 50 races, a 95% CI on a log-loss difference is roughly ±0.18. So differences under about 0.1 cannot be resolved without many more races.

### Gaps
- No F1-specific published log-loss, Brier, RPS or favourite-longshot study exists that I could find. Searches on Google-Scholar-style terms, SSRN and arXiv returned nothing F1-specific.
- No bookmaker (as opposed to Polymarket) F1 accuracy numbers. Polymarket F1 liquidity is about $0.8M matched per race (median, per EXP-004) and may be less sharp than Betfair or Pinnacle. This is **unverified**.

---

## 3. Bookmaker overround on F1 outrights, exchange differences, and how to remove the vig

### Takeaway
I found no published F1-specific overround figures. The internal measurement on Polymarket gives a book total of about 1.047 just before the race and about 1.07–1.08 earlier in the weekend. General sources put liquid exchange books at about 102%, with bookmaker multi-runner books higher. For removing the margin, proportional normalisation is the simplest and is usually rated least accurate. Shin and power methods shift probability away from longshots. In the internal F1 test the choice barely mattered (1.172 vs 1.169).

### Cited Findings
- **Polymarket F1 winner book totals:** 1.046 on average 5 minutes before the race, 1.073 before FP1, and 1.07–1.08 earlier in the weekend because thin longshots are overpriced. Books outside 0.85–1.35 were dropped as stale. — `ml/reports/MARKET_BENCHMARK.md`; `docs/experiments/EXP-004-market-benchmark.md`
- A liquid exchange market's overround is generally about 102%. — [Sporting Life](https://www.sportinglife.com/free-bets/guides/betfair-exchange-education/favourites-and-longshots)
- Exchanges set no odds and charge commission on winnings instead. That commission can equal or exceed a bookmaker's margin. Overround tends to be higher in thin and more uncertain markets. — [Sporting Life: overround explained](https://www.sportinglife.com/free-bets/guides/advanced/overround-explained); [Timeform](https://www.timeform.com/betting/betfair-exchange-education/favourites-and-longshots)
- **De-vig methods, as implemented in the R `implied` package:** — [CRAN implied vignette](https://cran.r-project.org/web/packages/implied/vignettes/introduction.html)
  - **Basic / multiplicative:** divides by the book sum. It "tend[s] to be the least accurate".
  - **Additive:** can give negative probabilities for longshots in multi-runner races (racing example from Clarke et al. 2017). It equals Shin for two outcomes.
  - **Power:** raises 1/odds to a power 1/k.
  - **Shin:** models a share z of insider money, with the bookmaker maximising profit.
  - **Odds-ratio, wpo, balanced-book and JSD** are also available. Of these, the vignette explicitly ties only wpo (margin proportional to odds, from Buchdahl) to favourite-longshot bias.
- Clarke's paper characterises the methods as follows: the power method changes probabilities by a constant power, equal distribution by an additive constant, and normalisation by a constant multiplier. — [Clarke, Swinburne research bank](https://researchbank.swinburne.edu.au/file/2069085d-5d5a-4f9c-9f1c-0c52472396cb/1/PDF%20(Published%20version).pdf). Search snippet only; the full text redirected and was not read.
- In soccer, Shin's model gave unbiased probabilities for the EPL, but both normalisation and Shin showed favourite bias in La Liga. — [Annals of OR, 2022](https://link.springer.com/article/10.1007/s10479-022-04722-3)
- Shin's insider assumption may not describe modern betting markets well. — [UCD WP2024_19](https://www.ucd.ie/economics/t4media/WP2024_19.pdf). Search snippet, not fully read.
- In a 2026 preprint, the estimated power constant was above 1.0 for every bookmaker (1.06–1.15), which it reads as evidence against both the multiplicative and power conversions. — [arXiv 2604.17194](https://arxiv.org/pdf/2604.17194). Search snippet, **unverified**.
- **Internal sensitivity check:** proportional vs power de-margining gave 1.172 vs 1.169 (post-quali) and 1.735 vs 1.730 (pre-FP1). — `ml/reports/MARKET_BENCHMARK.md`

### Inferences
- For a roughly 20-runner F1 book with a low overround (about 5%), the de-vig method moves log-loss by only about 0.005, because the winner is usually a short-priced driver. Method choice matters more for bookmaker books with 20–40% overround, where longshots are padded. In that case use power or Shin, and report proportional as a sensitivity check.
- A fair comparison uses the **sharpest available closing price** (Betfair Exchange last-traded or best back/lay midpoint, or Pinnacle where available) rather than a retail bookmaker.

### Gaps
- No sourced typical overround for UK or US bookmaker F1 race-winner books. EXP-004 says UK books "usually carry a bigger margin", but that is unsourced. Typical values are often quoted at 15–30% for retail F1 outrights, but I could not find a source, so that range is **unverified**.
- Betfair Exchange F1 liquidity and spreads are not documented in the sources found. EXP-004 also could not verify Betfair historic-data coverage of motor sport.

---

## 4. How odds move across a race weekend; how much practice sharpens the market

### Takeaway
Qualifying is the main information shock. The best quantitative evidence is internal: market log-loss goes from **1.735 pre-FP1** to **1.675 pre-quali** (after practice, and the sprint where there is one) to **1.172 just before the race**. Practice and sprint information is worth about 0.06 log-loss. Qualifying, the final grid and race-day information are worth about 0.5.

### Cited Findings
- Market log-loss by stage, internal Polymarket: pre-FP1 1.735 (48 races), pre-quali 1.675, post-quali 1.172 (50 races). — `ml/reports/MARKET_BENCHMARK.md`; `docs/experiments/EXP-004-market-benchmark.md` (pre-quali figure from the earlier EXP-004 run)
- Academic (results, not odds; 2006–2023, more than 7,800 driver-weekends):
  - Qualifying predicts finishing position better than any practice session: qualifying ρ = 0.763 vs P3 0.676, P2 0.674, P1 0.629 (2010–2023).
  - On a standardised basis qualifying is about 4× as influential as any practice session in an ordinal logit.
  - — [arXiv 2507.10966](https://arxiv.org/html/2507.10966v1)
- Anecdotal odds moves after qualifying:
  - 2023 Miami: Pérez went from +330 to −150 after pole. Verstappen drifted from −210 to +175 after qualifying ninth. — [Action Network](https://www.actionnetwork.com/motor-sports/f1-odds-miami-sergio-perez-pole-sunday-may-7-2023)
  - 2022 Miami: Leclerc's odds were "slashed" after pole. — [Oddschecker](https://www.oddschecker.com/us/insight/motorsport/f1/20220507-f1-odds-charles-leclercs-odds-slashed-after-qualifying-first-for-miami-grand-prix)
  - 2021 Silverstone: odds shifted dramatically after qualifying. — [Beyond the Flag](https://beyondtheflag.com/2021/07/17/formula-1-betting-odds-shift-dramatically-silverstone-qualifying)
  - 2026 British GP: after qualifying, Antonelli was odds-on at 2/5 and Hamilton and Leclerc 6/1. — [GPFans](https://www.gpfans.com/en/f1-news/1087249/f1-odds-british-grand-prix-2026-favourites-long-shots/)
- In practice, Friday sessions do move qualifying markets (2026 Australian GP example). — [Formula1.com](https://www.formula1.com/en/latest/article/australian-grand-prix-best-qualifying-bets-and-odds-as-2026-season-begins.6aesfZw6fEVBJQkONmsqty)
- An independent model's feature ablation (log-loss): grid only 0.1151; adding practice 0.1145 (about 0.5% gain); adding recent form 0.0975. — [codyk2/f1-winner-predictor](https://github.com/codyk2/f1-winner-predictor). This uses its own per-driver log-loss scale, not winner log-loss.

### Inferences
- Benchmarking must be **stage-matched**. A post-quali model should be compared with a market snapshot taken right after qualifying, not 5 minutes before the race, which also knows grid penalties, weather and any sprint result. The internal benchmark uses the 5-minutes-before snapshot, which makes it slightly harsh on the model. The same caveat appears in a public repo's Polymarket integration. — [rdgonzaga/f1-prediction issue #38](https://github.com/rdgonzaga/f1-prediction/issues/38)
- Practice sharpens the market only modestly on winner log-loss, but likely more on long-run race pace. That is where a model with good practice long-run features could add value.

### Gaps
- No systematic public study of F1 odds movements (opening vs closing, or by session). All non-internal evidence is anecdotal bookmaker or blog content.

---

## 5. Have public F1 models matched or beaten the market? What does "beating the market" mean for a non-betting product?

### Takeaway
I found no public F1 model with a credible, multi-season, out-of-sample result beating de-vigged market odds on log-loss. Public projects compare against grid or pole baselines, or claim wins on tiny samples. The internal model is about 0.08 behind post-quali (not significant) and about 0.13 behind pre-weekend, which already counts as close. A 50/50 blend roughly matches or slightly beats the market, but not significantly.

### Cited Findings
- A public project claims a model winner log-loss of 0.567 vs 1.569 for the market on **4 races**. That sample is too small to mean anything. — WebSearch snippet summary; the specific repository was not identified, so this is **unverified**.
- LightGBM pace model plus Monte Carlo simulator, 68 races (2023–2026): winner log-loss 1.13, winners called 39/68. It makes **no market comparison**. — [alefilippi2003/f1-predictor](https://github.com/alefilippi2003/f1-predictor). This is architecturally similar to the project model with a similar score.
- XGBoost project: beats grid-only logistic regression by 22.7% log-loss on 2022–2024 validation, and by 9.2% on the 2025 locked test (CI includes zero). It makes **no market comparison**. — [codyk2/f1-winner-predictor](https://github.com/codyk2/f1-winner-predictor)
- The internal betting simulation (flat stake when model > market) is not credibly positive. At 0% edge it returned −6.2% ROI (CI −47% to +50%); after 5% commission it was −9.9%. The earlier model lost about 51%. — `ml/reports/MARKET_BENCHMARK.md`; `docs/experiments/EXP-004-market-benchmark.md`
- Repos that treat the market as the real target score market winner log-loss beside the model's on the same races. — [rdgonzaga/f1-prediction issue #38](https://github.com/rdgonzaga/f1-prediction/issues/38)

### Inferences
- **For a non-betting product, "beating the market" should mean calibration and proper scoring, not profit:**
  - log-loss and Brier on identical races with stage-matched snapshots;
  - reliability diagrams;
  - a paired bootstrap CI on the difference;
  - "races where the model is better" counts.
- Profit-based tests are irrelevant to the product and very noisy (ROI CIs of about ±50% on 50 races).
- **Realistic targets:**
  - (a) Match the market within about 0.05 post-quali log-loss with a CI spanning zero.
  - (b) Show the model adds information, meaning a blend beats the market alone (the current blend is −0.020, not significant).
  - (c) Be well calibrated on favourites. The above-50% bin was the earlier model's main failure.
  - Clearly beating the closing market (a gap below −0.05 with a CI excluding zero) would be unusual in any sport and should be treated with suspicion, for example as leakage.
- About 150–200 matched races are probably needed to detect a 0.05 log-loss difference, given an observed CI half-width of about 0.18 on 50 races and roughly 1/√n scaling. This is an estimate, not sourced.

### Gaps
- No commercial F1 prediction provider publishes verified market-relative accuracy.
- No academic F1 forecasting paper benchmarks against odds that I could find.

---

## 6. Why is the market hard to beat?

### Takeaway
Markets pool many bettors' private information and are priced at the moment of the race, including information a model rarely has. Sharp money corrects mispricing. F1-specific information such as practice long runs, tyre data, upgrade intel, grid penalties and weather is absorbed quickly. These reasons are well grounded theoretically, but no F1-specific empirical study backs them.

### Cited Findings
- Information-based models explain market pricing through insiders (Shin) or the ratio of private information to noise (Ottaviani & Sørensen). — [Ottaviani & Sørensen, "Noise, Information and the Favorite-Longshot Bias"](https://igier.unibocconi.eu/sites/default/files/media/attach/131205.pdf); [Ottaviani & Sørensen, "Timing of Bets"](https://web.econ.ku.dk/sorensen/Papers/tobaflb.pdf)
- Racetrack evidence that misperception, not risk-love, drives the favourite-longshot bias. — [Wharton Rodney L. White Center](https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2014/04/1009.pdf)
- The internal post-quali market snapshot knows the official grid with penalties, the sprint result and race-day weather. — `docs/experiments/EXP-004-market-benchmark.md`
- Controversies and news move F1 odds overnight. — [GPFans](https://www.gpfans.com/en/f1-news/1073961/how-f1-controversies-move-betting-odds-overnight/)
- The market's lead over the model persists on non-sprint weekends (internal: 1.063 vs 1.097), so it is not only sprint information. — `ml/reports/MARKET_BENCHMARK.md`

### Inferences
- The market's main edge seems to be **confidence calibration on favourites**. The market's strong favourites won 69%, against 39% for the old model. Information the model lacks also contributes: race-sim long runs, team radio and paddock intel, live weather, and grid-penalty news.
- Practical routes for the model: add practice long-run pace and tyre-degradation features; recalibrate favourite probabilities (temperature or isotonic scaling on the top-k); and, for the product, show the market as context or use a model+market blend rather than claiming to beat it.

### Gaps
- No direct evidence on how much F1 market sharpness comes from insider or team information vs public practice data.
- Betfair vs Polymarket vs bookmaker sharpness for F1 is not compared anywhere I found.
