# Customer accuracy bar: what "good enough" looks like for an F1 fantasy and analytics product

Researched 2026-11-21. Scope is 2024 to 2026. Claims that are self-reported, dated or unverified are marked. The research ran to about 22 tool calls, so the list of competitors is not exhaustive. Reddit could not be read directly, so community sentiment is a gap.

## 1. Competitive landscape: which F1 prediction, fantasy-helper and analytics products exist, and what accuracy do they claim?

### Takeaway
The leading F1 Fantasy helper, F1 Fantasy Tools, publishes **no accuracy numbers**. It sells cheap utility (a team calculator, budget and price-change tools, league and rival analysis, elite-team data) for about EUR 2.50 to 6 a month on annual billing. F1 winner-prediction claims elsewhere are self-reported and unaudited, and they cluster around 50 to 60%. A betting-picks site (SportsLine) markets a "proven model" on almost exactly our hit rate: 34 of 57 winners, about 60%.

### Cited Findings
**F1 Fantasy helpers (the closest competitors)**
- F1 Fantasy Tools pricing page (current as of the fetch on 2026-11-21) — [F1 Fantasy Tools pricing](https://www.f1fantasytools.com/pricing):
  - **Free tier:** Team Calculator, weekly simulations, Budget Builder, Live Scoring, Elite Data, Statistics, Hindsight, and an FAQ with an AI assistant.
  - **Starter, EUR 2.50 a month billed yearly:** links your F1 Fantasy account, personal team suggestions, a private Discord channel, no ads.
  - **Pro, EUR 4.50 a month billed yearly:** Team Analyzer, League Analyzer, Season Summary, real-time scoring for your own teams.
  - **Pro Plus, EUR 6 a month billed yearly:** rival tracking, Simulation Builder, and a Team Planner marked "coming later".
  - "Elite Data" is built from the Global Top 500 and the Subscriber Top 500.
  - The page shows **no user counts and no accuracy claims**.
- F1 Fantasy Tools began on Patreon and announced it is "moving away from Patreon" to its own login and checkout — [Patreon page](https://www.patreon.com/f1fantasytools).
- Its Budget Builder shows the minimum points each driver or constructor needs to reach each price-change outcome. It also has a Price Gain Predictor inside the Team Calculator — [FanAmp](https://www.fanamp.com/f1-news/f1-fantasy-tools-major-update-august-2024); [FanAmp price gain estimator interview, 2023, dated](https://www.fanamp.com/articles/2023-fantasy-innovation-price-gain-estimator-and-interview-with-rhter).
- A Patreon post discusses a "potential new Price Change Algorithm for 2025". This shows that reverse-engineering the game's price mechanics is a core feature in this market — [Patreon post](https://www.patreon.com/posts/potential-new-124351728).
- A self-promotional tool site says other F1 fantasy tools charge for team optimisation and predictions, while its own features are free. This shows free competitors put pressure on price (unverified) — [sslip.io tool site](https://5-189-175-62.sslip.io/).

**F1 prediction games and apps (users predict, rather than a model)**
- **F1 Predict: Grand Prix Hub:** an "F1 Pro" in-app purchase at $29.99 and a weekly Pro at $4.99, according to App Store listings. Regional prices vary — [App Store](https://apps.apple.com/us/app/-/id6760902427).
- **Fantasy GP Pro 2026:** GBP 9.99, offering real-time prediction stats and league-specific charts — [Fantasy GP](https://fantasygp.com/gopro/).
- **Free alternatives:** Forecast 1, Finalpoint (scores how close your predicted order is), MyGrid — [Forecast 1](https://apps.apple.com/jo/app/forecast-1/id6467197410); [Finalpoint](https://apps.apple.com/us/app/finalpoint/id6749827283).

**Model-based F1 predictors and their claims**
- **SportsLine / CBS (a betting-picks site).** It claims its model "has nailed 34 of the 57 winners in Formula 1 since the start of 2023" (about 60%). This is a marketing claim with no public ledger in the snippet — [CBS Sports, 2025 Saudi GP](https://www.cbssports.com/motor-sports/news/formula-1-odds-picks-grid-start-time-2025-saudi-arabian-grand-prix-predictions-f1-bets-from-proven-model/); [SportsLine](https://www.sportsline.com/insiders/2025-formula-1-schedule-f1-picks-odds-austrian-grand-prix-projected-leaderboard-start-time-race-prediction-from-top-model/amp).
- **Mariana Antaya (a social-media data scientist).** She built a gradient-boosting model on FastF1 data. Her claim was 3 of 5 winners early in 2025, and she tracks mean absolute error rather than hit rate. Her audience grew on Instagram and TikTok and F1 team engineers reportedly contacted her. The article was dated 2025-04-26 — [Motorsport.com](https://www.motorsport.com/f1/news/fans-are-using-ai-to-predict-f1-race-results-and-the-software-is-only-getting-smarter/10717037/).
- **Open-source and student projects:**
  - A GitHub ensemble claims 75 to 80% "test accuracy" on 2024 data. The metric is unclear and the claim is unverified — [project page](https://mintlify.com/TomandJerry0811/Formula-1-prediction/resources/model-performance).
  - A demo page claims 87% with no method given — [demo](https://agnelsalve.github.io/f1-race-predictor/).
  - An IRJET student paper reports 52% exact-position accuracy and 73% top-5 identification — [IRJET](https://issuu.com/irjet/docs/a_ranking-based_prediction_model_fo_9732dcfc3bccb1).

**AWS F1 Insights (on TV)**
- AWS describes its graphics as giving "more accurate predictions" but publishes no accuracy audit. An AWS partnership manager said fans were initially hesitant about how a computer could predict an overtake. This is promotional — [About Amazon](https://www.aboutamazon.com/md/news/aws/f1-ai-insights-grand-prix).
- A 2019 critique (dated) said probability graphics would appeal to a narrow range of fans and were unlikely to impress casual fans — [PitPass](https://www.pitpass.com/63677/Videos-F1-reveals-new-TV-graphics-for-2019).

**Baseline that matters most: the pole-sitter win rate**
- In 2025, **14 of 20 grands prix were won from pole (70%)**, the highest rate in a decade. The rate was **38% in 2019**. The article is dated 2025-11-03 — [Motorsport.com](https://www.motorsport.com/f1/news/pole-position-has-been-vital-in-f1-2025-but-will-it-be-key-to-the-title/10773384/).
- 2026 pole counts were partial and partly inconsistent across sources, and no 2026 conversion rate was found — [RacingNews365](https://racingnews365.com/antonelli-remains-ahead-of-verstappen-for-now-in-impressive-f1-stat); [ESPN 2026 results](https://www.espn.com/f1/story/_/id/49535228/formula-1-2026-results-kimi-antonelli-lewis-hamilton-george-russell-winners-podium-final-positions-every-race).

### Inferences
- A 60% post-qualifying winner hit rate is **not a selling point by itself**. It equals a betting site's headline claim, and it may be **at or below the naive "pick the pole-sitter" baseline** in the same races. Pole converted 70% of the time in 2025, though only 38% in 2019. Before any marketing, the team should compute the pole baseline over the same 91 backtest races.
- The paying market (F1 Fantasy Tools) sells **decision utility, not prediction accuracy**: optimisation, price changes, league and rival intelligence, and elite-team data. Prices are anchored very low (about EUR 30 to 72 a year), and a generous free tier is expected.
- Nobody in F1 seems to publish a calibrated, timestamped, public probability ledger. That is an open space for differentiation.

### Gaps
- No subscriber counts for F1 Fantasy Tools or any F1 helper were found.
- I could not find the official F1 Fantasy's own in-game "expert" or AI predictor features for 2026, if any exist.
- I did not survey YouTube or Substack modellers or Kaggle notebooks for track records. No reliable source surfaced in the searches.

## 2. Is winner hit rate the right metric to sell? How do prediction products in other sports present accuracy?

### Takeaway
Credible forecasters sell **calibration and skill over a baseline** (Brier skill score, calibration plots, full track records), not hit rates. Fantasy football's trust benchmark is FantasyPros, which runs a **third-party-validated, transparent accuracy leaderboard** that ranks sources against each other.

### Cited Findings
- **FiveThirtyEight's "Checking our work".** It judges forecasts mainly on calibration: whether events given about 30% happen about 30% of the time. It shows calibration plots and **Brier skill scores against an unskilled historical baseline**, and it covered sports models too, such as NFL games — [538 checking our work](https://projects.fivethirtyeight.com/checking-our-work); [NFL games](https://projects.fivethirtyeight.com/checking-our-work/nfl-games); [538, "When we say 70 percent…" (2019, dated)](https://fivethirtyeight.com/features/when-we-say-70-percent-it-really-means-70-percent).
- 538 openly discussed its weak points. It found it was underconfident (too few upsets), it warned that small samples make calibration hard to judge, and it admitted gaps in its pre-2013 record-keeping — [538 Senate dos and don'ts](https://fivethirtyeight.com/features/some-dos-and-donts-for-evaluating-senate-forecasts); [Nate Silver, how to judge an election model](https://www.natesilver.net/p/how-to-judge-an-election-model).
- **FantasyPros:**
  - Separate draft and in-season accuracy competitions. Each expert's rankings are compared with actual fantasy results, and in-season experts are ranked by an "Accuracy Gap".
  - There are minimum-participation rules: in 2022, 163 weekly experts qualified, and 225 experts entered the 2024 draft contest.
  - The method is published and **validated by Prof. Jeffrey W. Ohlmann, PhD**, and it has been stable since about 2015 to 2016.
  - Sources: [FantasyPros methodology](https://support.fantasypros.com/hc/en-us/sections/115000719388-Accuracy-Methodology); [in-season methodology](https://fantasypros.com/about/faq/football-inseason-accuracy-methodology); [2025 most accurate experts](https://www.fantasypros.com/2026/01/2025-fantasy-football-rankings-most-accurate-experts); [2022 weekly](https://fantasypros.com/2023/01/2022-fantasy-football-weekly-rankings-most-accurate-experts).
- **Opta / The Analyst "supercomputer":**
  - Match probabilities come from **betting market odds plus Opta Power Rankings**, and season outcomes come from simulation — [Opta predictions explainer](https://theanalyst.com/articles/opta-football-predictions).
  - Its accuracy reviews are self-written ("earned its keep"). I found no independent calibration audit — [Opta 2023-24 review](https://theanalyst.com/eu/2024/05/opta-supercomputer-premier-league-2023-24-predictions/).
  - Misses get publicised, such as Chelsea's 62% pre-season top-4 chance in 2022-23 — [SportsLens](https://sportslens.com/uk/?p=504697).
- Antaya's F1 model reports mean absolute error of finishing positions rather than hit rate — [Motorsport.com](https://www.motorsport.com/f1/news/fans-are-using-ai-to-predict-f1-race-results-and-the-software-is-only-getting-smarter/10717037/).

### Inferences
- Lead with **"our probabilities are honest"**: a calibration chart, Brier or log-loss skill against both the pole-sitter baseline and the grid-order baseline, and a season-to-date ledger. Being "slightly behind betting markets on log-loss" is normal. Opta openly uses market odds as an input, and being close to the market is a credible claim.
- For fantasy users, the metric that matters is **expected F1 Fantasy points accuracy**: rank correlation or mean absolute error of projected against actual points per driver and constructor, plus points gained by following the optimiser. Win hit rate matters much less.
- A FantasyPros-style comparison table would be the strongest proof of skill, but no F1 equivalent exists: our projections against F1 Fantasy Tools' simulations, against picking by price, and against the elite-team consensus.

### Gaps
- I found no Dunks & Threes or The Athletic accuracy-presentation pages.
- FantasyPros' exact formulas were not fetched in full.

## 3. Fantasy specifics: the size of the improvement users notice, willingness to pay, prices, player base

### Takeaway
F1 Fantasy is large and growing: **about 2.7 to 2.75 million teams in 2025**, a record, with 1.5 million sign-ups the year before. Willingness to pay for F1 helpers is proven but **low-priced**: about EUR 30 to 72 a year, GBP 9.99 for a season, or a $30 app bundle. I found no evidence on how big an accuracy gain paying users actually notice.

### Cited Findings
- **2025 participation:** "more than 2.75 million teams entered in 2025", an all-time record. The team-hosted Ferrari and McLaren mini leagues each passed 100,000 players. The article is dated 2025-12-03 — [FanAmp](https://www.fanamp.com/f1-news/mini-leagues-thrive-in-another-successful-season-for-f1-fantasy-2025).
- Another source gives 2.7 million teams in 2025, with growth strongest in the US, UK and Asia-Pacific. The article is dated 2026-02-24 — [Motorsport.com AU](https://au.motorsport.com/f1/news/f1-fantasy-2026-prizes-and-changes-coming-to-this-season-explained/10800061/).
- The previous season had a record 1.5 million sign-ups, per F1. Teams and sign-ups are different units and should not be compared directly — [Formula1.com](https://www.formula1.com/en/latest/article/f1-fantasy-pick-your-2025-team-now-for-a-chance-to-win-some-amazing-prizes.4r9590QMH1isvW0pwVg6aO).
- **2026 rules:** net-basis transfers (you can try changes and revert without using a transfer), 3 transfers with 1 carry-over, the sprint DNF penalty halved to -10, 11 teams and 22 drivers (Cadillac added), a $3m minimum price, and the $100m cap — [Motorsport.com AU](https://au.motorsport.com/f1/news/f1-fantasy-2026-prizes-and-changes-coming-to-this-season-explained/10800061/).
- **Wider fantasy market:**
  - The FSGA estimates 57 million US and Canadian fantasy players in the past 12 months, and 84 million in fantasy or betting combined in 2025 — [FSGA](https://thefsga.org/?p=56541).
  - Global market estimates vary widely: $31.6bn (IMARC) and $39.3bn (GMInsights) for 2025 — [Sigma](https://sigma.world/news/fantasy-sports-market-2025-34b-2030-67b/); [GMInsights](https://www.gminsights.com/industry-analysis/fantasy-sports-market).
  - A claim of "$450M a year on in-app fantasy tools" is **unverified, low-quality** — [WifiTalents](https://wifitalents.com/fantasy-sports-industry-statistics/).
- **F1 helper prices:** F1 Fantasy Tools EUR 2.50, 4.50 and 6 a month billed yearly — [pricing](https://www.f1fantasytools.com/pricing). Fantasy GP Pro GBP 9.99 for 2026 — [Fantasy GP](https://fantasygp.com/gopro/). F1 Predict Pro $29.99 or $4.99 a week — [App Store](https://apps.apple.com/us/app/-/id6760902427).

### Inferences
- **Rough ceiling (illustrative only):** if 1 to 3% of about 2.7 million teams (fewer unique players) paid about EUR 40 a year, that is roughly EUR 1 to 3 million a year in revenue across the category. The pricing ceiling is set by F1 Fantasy Tools' generous free tier.
- In a game where luck dominates single weekends, users likely cannot perceive small accuracy gains week to week. They feel speed, convenience and season-long rank gains. This is inferred, not evidenced.

### Gaps
- No survey of fantasy-tool willingness to pay or of perceived accuracy gains was found.
- I found no count of unique F1 Fantasy players for 2025 or 2026, and no FSGA spending-per-player figure on tools.

## 4. Features beyond accuracy, trust in track records, and legal positioning

### Takeaway
What the market leader charges for and gives away shows what drives adoption: **optimiser and calculator, price-change prediction, live scoring, league and rival analysis, elite-team data, account linking, Discord community**. Trust in prediction products depends on **locked, timestamped, complete records (losses included) that a third party grades**. Legally, avoid odds, value-bet or ROI framing, and avoid using F1 marks in a way that implies affiliation.

### Cited Findings
- **Features:**
  - F1 Fantasy Tools free and paid features: Team Calculator, simulations, Budget Builder (price-change thresholds), Live Scoring, Elite Data, Hindsight; paid adds account linking, personal suggestions, private Discord, League and Team Analyzer, rival tracking — [pricing](https://www.f1fantasytools.com/pricing).
  - F1 Fantasy Tools' League Analyzer is one of its paid hooks — [FanAmp](https://www.fanamp.com/articles/introducing-league-analyzer-from-f1-fantasy-tools).
  - Typical community questions are about transfer penalties (is a -10 hit worth it?) and unused budget. These are decision-support questions, not "who wins" questions — [r/F1Fantasy mirror](https://reddit.sudovanilla.org/r/F1Fantasy).
  - Mini leagues and private leagues drive engagement: Ferrari and McLaren leagues each passed 100,000 players — [FanAmp](https://www.fanamp.com/f1-news/mini-leagues-thrive-in-another-successful-season-for-f1-fantasy-2025).
- **Trust:**
  - Credible tipster records are timestamped at publication, can't be edited or deleted, are graded by a neutral system, include losses, and state their sample size and date range — [Sigma, "verified performance is new trust layer"](https://sigma.world/news/tipsters-verified-performance-is-new-trust-layer/); [Sporting Life guide](https://sportinglife.com/free-bets/guides/advanced/how-to-identify-a-good-tipster); [Betshoot](https://www.betshoot.com/betting-guides/how-to-choose-the-top-bettors/).
  - These sources come from vendors with a stake in verification.
  - FantasyPros' third-party-validated, published methodology is the fantasy equivalent — [FantasyPros](https://support.fantasypros.com/hc/en-us/sections/115000719388-Accuracy-Methodology).
- **Legal and brand:**
  - F1's guidelines are relaxed toward fans but draw the line at use "in a materially commercial manner". The marks belong to Formula One Licensing BV and must not be used as nouns or in the possessive. Linking must not create an unauthorised association — [F1 guidelines](https://www.formula1.com/en/toolbar/guidelines.html); [Madring brand-usage guide](https://www.madring.com/doc/normativa-uso-marca-f1/official_guide_to_formula_1_brand_usage_and_commercial_rights_.pdf).
  - A report covers F1 acting against creators using "F1" in their branding — [news.gp](https://news.gp/en/f1-vs-content-creators-using-f1-in-their-branding).
  - Unofficial apps carry "not affiliated" disclaimers, for example GridRival — [GridRival notice](https://support.gridrival.com/en/articles/4665738-unofficial-application-right-of-publicity-notice).

### Inferences
- Speed after qualifying (fresh projections before the F1 Fantasy lock) and a **one-tap optimiser that uses our expected points** are likely the product's core value. Explanations ("why this driver") and a public ledger turn a model that is "60% and slightly behind the market" into a trustworthy product.
- Publish a **pre-lock, timestamped snapshot every weekend** (the repo already takes pre-lock and post-quali snapshots), graded automatically against results, with a calibration chart. This copies best practice from both 538 and tipster verification.
- **Positioning:**
  - Say "probabilities and fantasy projections", not "picks" or "tips".
  - Don't show odds comparisons, edge or ROI, which reads as betting.
  - Avoid "F1" in the product name or logo, and add a non-affiliation disclaimer.
  - Advertising standards (for example the UK ASA) would require accuracy claims to be substantiated. That is a general principle; no specific source was fetched.

### Gaps
- I found no direct user research on how much explanations or a public track record raise conversion or retention.
- Gambling-law boundaries for "prediction" content (UK, EU, India, US states) were not researched in depth. The trademark and positioning points above are not legal advice.
