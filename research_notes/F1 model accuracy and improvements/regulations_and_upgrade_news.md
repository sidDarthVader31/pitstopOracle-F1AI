# Regulations PDFs and upgrade news as model inputs

Scope: does (1) putting FIA regulation PDFs "in training data" or (2) an RSS feed of F1 news about upgrades help our tabular gradient-boosted model (about 2,300 driver-race rows, 2022 to 2026) that feeds a Monte Carlo simulator? What is a better way to capture the same information? Research date: 2026-11-21. Times are IST, with the original zone in brackets.

Labels used below: **Verified** means a cited source states it. **Inference / Recommendation** means it is my reasoning and has not been tested on our data.

---

## Q1. Can unstructured regulation text improve a tabular race-outcome model, and what is the better encoding?

### Takeaway
No, not directly. A gradient-boosted tree model only learns from numeric or categorical columns, so a PDF cannot be "training data" for it. What is predictive in the regulations is a small set of facts that change by season, by team or by race: the regulation era, each team's aero testing (ATR) allowance, power unit (PU) component counts and the resulting grid penalties, and the sprint format. Each of these is better encoded as a hand-built column from a structured source than by feeding the text to an LLM.

### Cited Findings
- **Verified:** The aero testing sliding scale (ATR) has existed since 2021. Each team's wind tunnel and CFD allowance depends on its previous championship position and resets twice a year (1 Jan and mid-year) — [The Race, "The aero restrictions each F1 team will face in 2026"](https://www.the-race.com/formula-1/the-aero-restrictions-each-f1-team-will-face-in-2026/)
- **Verified:** For the period from 1 Jan 2026 (based on the final 2025 order), McLaren as 2025 champion has the tightest limits and Alpine and new entrant Cadillac the loosest. Haas, moving from 6th to 8th, gained a 10% boost (+32 wind tunnel runs, +200 CFD items versus H2 2025). Red Bull, Racing Bulls and Aston Martin each lost 16 wind tunnel runs and 100 CFD items. The article gives changes, not full totals — [The Race](https://www.the-race.com/formula-1/the-aero-restrictions-each-f1-team-will-face-in-2026/)
- **Verified:** The authoritative ATR table is in the 2026 F1 Regulations Section F (Operational), Article F4. Issue 07 is dated 2026-04-28 — [FIA Section F iss 07 PDF](https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_f_operational_-_iss_07_-_2026-04-28.pdf)
- **Verified, secondary only:** A search summary of the original 2021 scheme said the top team got 90% of baseline testing in 2021 and 70% for 2022 to 2025. An Autosport summary described it as roughly -25% for the leader and +15% for last place. These may use different baselines, so check them against the FIA text — [Formula1.com sliding-scale explainer](https://www.formula1.com/en/latest/article.how-f1s-new-sliding-scale-aero%20-tests-rules-work-and-quel-impact-they-will.pn0sG8N4A0cjbNRbdYx8a.html)
- **Verified:** PU penalties: the first time a driver exceeds the allocation for a component costs 10 grid places, and each further excess costs 5. A penalty above 15 places sends the driver to the back of the grid. Previously used components can be refitted without penalty — [Formula1.com beginner's guide to PU penalties](https://www.formula1.com/en/latest/article/the-beginners-guide-to-f1-engine-and-gearbox-penalties.2TSy7BFgEvdNLojGLWS3F1); [GPFans explainer](https://www.gpfans.com/en/f1-news/1091251/f1-engine-penalties-grid-drops-explained/)
- **Conflicting:** Sources disagree on the 2026 allocation counts. Some list 4 ICE, 4 turbo, 4 exhaust, 3 MGU-K, 3 energy store, 3 control electronics — [RacingNews365](https://racingnews365.com/f1-2026-engine-rules-and-penalties-explained); [SportsDigest](https://sportsdigest.in/?p=198558). Others describe 3 ICE plus 1 one-off 2026 bonus, and similar bonuses for other parts — [Formula1.com](https://www.formula1.com/en/latest/article/the-beginners-guide-to-f1-engine-and-gearbox-penalties.2TSy7BFgEvdNLojGLWS3F1). The rule text is in the [FIA 2026 PU Sporting Regulations](https://FIA.com/sites/default/files/fia_2026_formula_1_sporting_regulations_pu_-_issue_3_-_2023-10-25.pdf). Plausible reconciliation: 3 base plus 1 bonus equals 4. Not confirmed against the latest issue.
- **Verified:** A later rule change removed the conversion of unused penalty places into in-race time penalties — [Formula1.com, "Power unit and penalty rule changes approved"](https://www.formula1.com/en/latest/article/power-unit-and-penalty-rule-changes-approved.6kqPFuuan0GEP76mE3ca4G)
- **Verified:** Per-driver PU usage for 2026 is tracked publicly, sourced from the FIA's per-event PU documents — [Formula1.com, "How many PU components has each driver used in 2026"](https://www.formula1.com/en/latest/article/how-many-power-unit-components-has-each-driver-used-in-2026-so-far.6DLZYWn0uEpsB0409mFRTF); [f1-fansite 2026 used PU elements](https://www.f1-fansite.com/2026-formula-1-season/2026-used-formula-1-power-unit-elements/); [f1technical, fresh PU components at British GP](https://www.f1technical.net/news/28871)
- **Verified:** Grid penalties for exceeding PU limits are announced per event, for example several drivers penalised at one 2026 round — [Formula1.com, "Hadjar, Lindblad and Colapinto hit with grid penalties"](https://formula1.com/en/latest/article/hadjar-lindblad-and-colapinto-set-for-grid-penalties-at-bahrain-gp-in-malaysia.3eufcSTLQCJfXZ5kq3wYlt)
- **Verified:** A community project has turned the 2026 regulations into structured web docs, which can serve as a reference when hand-coding features — [TracingInsights 26Regs, power unit](https://mintlify.com/TracingInsights/26Regs/technical/power-unit)

### Inferences
- **How LLMs and RAG differ from training data (explanation):** Our model learns a function from columns to an outcome, using about 2,300 labelled examples. Regulation text has no label and no per-row variation: the same PDF applies to every driver in a season. As a column it would be constant within a season, so it collapses into a "season" or "era" indicator the model already has or could get from one flag. RAG (retrieval-augmented generation) is different: at question time it looks up relevant text and hands it to an LLM to read. That helps a chatbot answer "what is the PU allocation?", but it produces no numeric signal for the tree model unless a person or an LLM turns the answer into a column. F1 analogy: the regulations are the rulebook. The model needs the effect of the rules on each car (lap time, grid slot), not the rulebook itself.
- **Recommendation, hand-built regulation features ranked by expected value:**
  1. `regulation_era` (2022 to 2025 ground effect versus 2026 new chassis and PU). Also `races_into_era`, because pecking orders move most early in an era. Use it to down-weight or segment pre-2026 rows when predicting 2026. Probably the highest value, and it costs one line.
  2. `grid_penalty_places`, `starts_from_pitlane` and `pu_new_elements_this_event` per driver. These directly shift the starting grid the simulator uses. They come from FIA per-event documents (penalty decisions, PU usage), not from the regulations text.
  3. `pu_elements_used_vs_allocation` per driver per component, as a forward-looking penalty-risk signal. It can be derived from cumulative usage and the allocation constant.
  4. `atr_pct` per team per half-season (a lookup from the F4 table and the constructors' order at the reset date). Expect a weak, slow effect: it acts over months and is mostly collinear with last season's championship position, which our form features already capture. Low priority with about 2,300 rows.
  5. `is_sprint_weekend` (fewer practice sessions, which matters for teams bringing upgrades) and `cost_cap_breach_flag` (rare, effectively none in the sample). Low value.
  6. 2026-specific technical rules (active aero, roughly 50/50 electric/ICE power split) have no per-row variation across teams. Their effect shows up through team pace in 2026, which the era flag plus recent-form features capture. Track-type interactions (energy-recovery-limited circuits) may matter, but that is a hypothesis.
- **Inference:** With about 2,300 rows, every extra weak feature risks overfitting. Prefer 2 to 4 strong regulation-derived columns and test each by time-split backtest (train on earlier races, test on later ones).

### Gaps
- Exact 2026 ATR percentages per position, and the mid-2026 reset table: the FIA F4 PDF was not text-extracted here.
- Definitive 2026 PU allocation numbers (conflicting secondary sources).
- No published study measuring whether ATR allowance predicts race results. I found none.

---

## Q2. Does the FIA publish official upgrade information? (Car Presentation Submissions)

### Takeaway
Yes. Every Grand Prix the FIA publishes a "Car Presentation Submissions" PDF listing each team's new aero and bodywork parts, with a fixed per-part structure. It comes out on Friday before FP1, so it is available before qualifying and safe to use in a pre-quali prediction if we timestamp it. This is a far better upgrade signal than news RSS. The rule began in 2022, not 2023 as the brief assumed. I found no existing open dataset or scraper for these PDFs.

### Cited Findings
- **Verified:** The process was announced in November 2021 (Ross Brawn) and formalised by the FIA in February 2022. Teams declare the "name and brief description of all major aerodynamic and bodywork components and assemblies" not run at the previous event. Teams submit it to the FIA on Thursday afternoon. It becomes public at the Friday car display, no later than 90 minutes before FP1 — [Motorsport.com, "F1 new show-and-tell technical sessions"](https://www.motorsport.com/f1/news/f1-new-show-and-tell-technical-sessions/8310121/)
- **Verified, from reading the PDF directly:** Example document: [2026 British GP Car Presentation Submissions](https://www.fia.com/system/files/decision-document/2026_british_grand_prix_-_car_presentation_submissions.pdf). It is 18 pages, 3.2 MB, and has a machine-readable text layer (pypdf extracts it cleanly). The cover sheet reads: From "The FIA Formula 1 Media Delegate", To "All Teams, All Officials", Document 13, Date 03 July 2026, Time 09:54 local, which is 14:24 IST (09:54 BST). There is one page or table per team (all 11 teams, including Audi and Cadillac). The columns are: `Updated component` | `Primary reason for update` | `Geometric differences compared to previous version` | `Brief description on how the update works (min 20, max 100 words)`. Example McLaren rows: "Front Corner / Performance - Flow Conditioning / New Front Brake Duct" and "Floor Furniture / Performance - Flow Conditioning / Revised Floor Board and Furniture". Teams with nothing new show "No updates submitted for this event." Reason values seen in this file include "Performance - Flow Conditioning" and "Performance - Local …" (local load).
- **Verified:** URL patterns. 2024 used `https://www.fia.com/sites/default/files/decision-document/2024 <Event> Grand Prix - Car Presentation Submissions.pdf` (e.g. [2024 Japanese GP](https://www.fia.com/sites/default/files/decision-document/2024%20Japanese%20Grand%20Prix%20-%20Car%20Presentation%20Submissions.pdf)). 2025 and 2026 use `https://www.fia.com/system/files/decision-document/<yyyy>_<event>_grand_prix_-_car_presentation_submissions.pdf` (e.g. [2025 Australian GP](https://fia.com/system/files/decision-document/2025_australian_grand_prix_-_car_presentation_submissions.pdf), [2026 Miami GP](https://www.fia.com/system/files/decision-document/2026_miami_grand_prix_-_car_presentation_submissions.pdf)). Search also surfaces 2024 Emilia Romagna, Hungary, British, Chinese, Canadian, Austrian and Miami, and 2026 Chinese and Belgian — [FIA decision-document search results](https://www.fia.com/sites/default/files/decision-document/2024%20Emilia%20Romagna%20Grand%20Prix%20-%20Car%20Presentation%20Submissions.pdf)
- **Verified:** The FIA's public RSS feeds cover only press releases (`https://www.fia.com/rss/press-release`) and news (`https://www.fia.com/rss/news`). There is no RSS feed for F1 decision documents, so these PDFs must be found by scraping the documents page or guessing URLs — [FIA RSS page](https://www.fia.com/media-center/rss-feed)
- **Verified:** No repo was found that scrapes Car Presentation Submissions. Related building blocks exist: "fia-doc" (Python parsers for FIA race PDFs such as entry lists, classifications and pit stops), listed in [awesome-f1](https://github.com/subinium/awesome-f1), and an old BeautifulSoup gist for the FIA documents page — [gist](https://gist.github.com/lmeulen/4652cd15f98b8cc3b07c595814424852)
- **Verified, analysis that upgrades predict pace (noisy):** Motorsport.com (Kevin Hermann, 5 May 2026) counted new parts at the 2026 Miami GP: Ferrari 11, Cadillac 9, Red Bull 7, McLaren 7, Alpine 6, Racing Bulls 6, Mercedes 2, Haas and Audi 3 combined, Aston Martin 0. It compared quali and race pace against the season average with a track adjustment. Red Bull gained about +0.7 s/lap (adjusted) and McLaren about +0.87, but Ferrari's 11-part package came out about -0.18 adjusted, and Aston Martin gained +0.28 with no new parts — [Motorsport.com Miami data](https://www.motorsport.com/f1/news/miami-data-red-bull-makes-major-gains-ferrari-update-falls-flat/10818335/). A search summary attributed an "about 0.23 s" upgrade value to Ferrari, while the fetched article attributes about +0.23 to Williams. Treat the 0.23 figure as unreliable.
- **Verified:** An F1MATHS analysis of the same Miami "upgrade festival" reportedly found the correlation between upgrade volume and pace gain "not perfect" but showing a general trend. I could only see the search snippet (fetch returned 403) — [f1technical F1MATHS](https://www.f1technical.net/news/28517)
- **Verified:** Upgrades can over-deliver. McLaren's 2024 upgrade surprised even the team — [The Race, Gary Anderson verdict](https://www.the-race.com/formula-1/f1-upgrade-surprised-even-mclaren-gary-anderson-verdict.md)

### Inferences
- **Recommendation, implementation sketch:**
  1. Backfill. For each event from 2022 to 2026, build the URL from the schedule using the year-specific pattern and fetch the PDF. Fall back to scraping the FIA F1 documents listing page for the event. Store the raw PDF plus `published_at` from the cover sheet (local time, converted to UTC).
  2. Parse with pypdf or pdfplumber. Split per team on the "Car Presentation – <GP>" header and parse table rows: component area, reason category, geometric change, description.
  3. Features per team per event (joined to both driver rows): `n_upgrade_parts`, `n_performance_parts` (reason starts with "Performance"), `n_circuit_specific_parts` (expected to be a low-downforce or cooling kit, not a real step), a `has_floor_or_sidepod_or_wing_update` flag on major areas, and `upgrade_parts_last_3_events` (cumulative development). Optional: an LLM classifies each description into area × {major, minor} and ignores the hype words. The fixed 20 to 100 word format limits the hype anyway.
  4. Interactions: `n_upgrade_parts × is_sprint_weekend` (less practice to bed parts in). Track-adjusted pace delta as the target for evaluation.
  5. Expect a small, noisy effect (the Miami example shows Ferrari 11 parts with no gain and Aston Martin 0 parts with a gain). Validate with a time-split backtest. The most useful version is likely "large package flag" × pre-quali prediction. After qualifying, the quali result already reflects most of the upgrade's effect.
- **Inference:** The F1 analogy is that the paddock already reads the PU usage, penalty and car presentation documents. These are the "official team radio" equivalents for development, whereas news is pit-lane gossip.
- **Inference:** Because the document is time-stamped about 90 minutes before FP1, there is no look-ahead leakage for pre-quali predictions as long as we join on `published_at < prediction_time`.

### Gaps
- Exact date the documents began appearing in their current format (with the "Primary reason" and "Geometric differences" columns). The 2022 to 2023 versions may differ. Check one 2022 and one 2023 PDF.
- Full list of "Primary reason" categories. Only the Performance categories were confirmed in the British GP 2026 file. Circuit-specific and reliability categories are expected from memory, unverified.
- No open dataset of parsed submissions, and no rigorous multi-season study of upgrades versus pace was found.

---

## Q3. News/RSS: sources, terms of use, turning news into features, risks

### Takeaway
RSS feeds exist for Formula1.com, Autosport, Motorsport.com, ESPN and Sky Sports, and probably RaceFans (WordPress). Their terms generally restrict use to personal or non-commercial purposes, which matters for a 2027 commercial launch. The upgrade information they carry mostly repeats the official FIA submissions with added hype. News is useful mainly for things with no official document yet (driver changes, injuries), and only with strict timestamping.

### Cited Findings
- **Verified, feed URLs (each appears as an XML feed in search):** Formula1.com `https://www.formula1.com/en/latest/all.xml`; Autosport `https://www.autosport.com/rss/feed/f1`; Motorsport.com `https://www.motorsport.com/rss/f1/news/`; ESPN `https://www.espn.com/espn/rss/f1/news`; Sky Sports `https://www.skysports.com/rss/12433` — [search results, Feedspot directory](https://rss.feedspot.com/formula_one_rss_feeds)
- **Not verified:** RaceFans is listed in feed directories ([feeder.co](https://feeder.co/discover/05ecd95b89/racefans-net)), but I did not confirm a direct feed URL. A WordPress `/feed/` path is likely. No The Race feed was confirmed.
- **Verified:** The Autosport terms of use grant access on condition the site is not used for commercial purposes without prior written permission. RSS is not mentioned — [Autosport Terms of Use](https://www.autosport.com/info/terms-of-use/)
- **Verified:** Formula1.com legal notices allow a copy of content "for your personal non-commercial use only", with copyright notices kept intact — [Formula1.com Legal Notices](https://www.formula1.com/en/information/legal-notices.7egvZU48hzrypubGBNcQKt)
- **Verified:** The FIA's RSS feeds are press releases and news only, with no RSS-specific terms. General T&Cs are linked separately — [FIA RSS page](https://www.fia.com/media-center/rss-feed); [FIA T&Cs](https://www.fia.com/file/83930/download)
- **Verified, look-ahead and memorisation risk when an LLM processes historical news:** Gao, Jiang and Yan propose a statistical test and find that LLM memorisation "substantially amplifies" the apparent predictive power of news-based forecasts — [arXiv 2512.23847](https://arxiv.org/abs/2512.23847). FinCAD (May 2026) reports that suppressing memorised outcomes cuts in-sample backtest returns by up to 67% on memorised dates — [arXiv 2605.24564](https://arxiv.org/abs/2605.24564). The counterpoint: "chronologically consistent" LLMs find the bias effects modest — [arXiv 2502.21206](https://ar5iv.labs.arxiv.org/html/2502.21206). A review of 164 finance-LLM papers found only 26.8% mention look-ahead bias — [arXiv 2602.14233](https://www.arxiv.org/pdf/2602.14233)

### Inferences
- **Recommendation:** If news is used at all, (a) store each item's `pubDate` and our own `fetched_at`, and only use items with `fetched_at < prediction cutoff`. RSS only gives recent items, so history cannot be backfilled reliably, and backtests on old news are suspect. (b) Use an LLM only for extraction into fixed fields: `{team, driver, event, info_type ∈ [upgrade, driver_change, injury, penalty, PU_change, other], car_area, claimed_magnitude ∈ [minor, major], source, pubDate}`. (c) Store only extracted facts plus a link, not full article text (copyright). (d) Avoid sentiment scores: team PR hype is uniformly positive and non-predictive. That last point is my inference, not tested.
- **Inference:** An LLM asked about the 2022 to 2025 races may already "know" the results, so any backtest where an LLM reads old news overstates accuracy. Forward-test only (collect from now, evaluate on 2027 races).
- **Inference, licensing:** For a commercial 2027 launch, prefer factual data from official documents. Facts are generally not copyrightable, and FIA documents are public. Reuse of publisher feeds should get written permission or rely only on extracted facts with links. This is not legal advice; check with counsel.

### Gaps
- Explicit RSS licence terms for Motorsport.com, The Race, RaceFans and Sky (not fetched).
- Whether The Race has a public RSS feed.

---

## Q4. Other structured signals worth more than news

### Takeaway
The highest-value additions are official and time-stamped: grid penalties and pit-lane starts (which change the grid the simulator starts from), PU element usage, car presentation submissions, weather forecast at prediction time, and driver changes from the FIA entry list. Pirelli tyre compound choice per event is a modest track-descriptor feature.

### Cited Findings
- **Verified:** The FIA publishes per-event PU element usage, and penalties for excess components are announced as decisions. Media aggregate them per driver — [Formula1.com PU usage 2026](https://www.formula1.com/en/latest/article/how-many-power-unit-components-has-each-driver-used-in-2026-so-far.6DLZYWn0uEpsB0409mFRTF); [PlanetF1, "How close are drivers to a grid penalty"](https://www.planetf1.com/news/how-close-are-drivers-to-a-grid-penalty-kimi-antonelli-most-at-risk)
- **Verified:** The "fia-doc" parsers cover entry lists, tyre compounds, classifications, lap times and pit stops from FIA PDFs — listed in [awesome-f1](https://github.com/subinium/awesome-f1)

### Inferences
- **Recommendation, priority order:** (1) grid penalties and pit-lane starts, applied to the simulator's starting grid (direct, large effect); (2) car presentation features (Q2); (3) forecast rain probability and temperature at prediction time. Use archived forecasts, not actual weather, to avoid leakage. Open-Meteo offers a free historical-forecast archive, which I did not verify in this session. (4) `driver_change` / `rookie_or_substitute` flag from the entry list; (5) Pirelli compound step (C1 to C6 nominations), which is weak.

### Gaps
- The Pirelli compound nomination source and format were not verified in this session.
- The weather-forecast archive source was not verified in this session.

---

## Q5. How others have used news or LLMs in sports prediction, and with what results

### Takeaway
The evidence is thin and mixed. Small studies show LLM or news-derived context giving marginal, sometimes statistically insignificant gains over structured baselines. I found no F1-specific study showing news features improve race prediction.

### Cited Findings
- **Verified:** A Porto master's thesis (2026) on player-rating prediction from pre-match news found LLM-derived context helped only conditionally. Cross-referenced features cut midfielder RMSE by 3.4% against a statistical baseline and 4.3% against an average baseline, with gains statistically indistinguishable from a benchmark in one comparison — [Repositório Aberto U.Porto](https://repositorio-aberto.up.pt/bitstream/10216/175998/2/787181.pdf)
- **Verified:** A college basketball study used team tweets as context for zero- and few-shot LLM winner prediction — [Gonzaga repository](https://repository.gonzaga.edu/comscischol/3)
- **Verified:** A preprint reports that LLMs given numeric match features as text matched conventional ML accuracy without training. That is no better than ML — [OSF/Sciety e5wpy](https://sciety.org/articles/activity/10.31235/osf.io/e5wpy_v2)
- **Verified:** "Integrating LLM Sentiment Analysis into Machine Learning for Soccer Betting" (IEEE ICDMW 2025) combines LLM sentiment with ML. I did not obtain its results — [Crossref](https://api.crossref.org/works/10.1109%2FICDMW69685.2025.00262)
- **Verified:** SUMMIR (arXiv 2604.04947) covers about 7,900 news articles for 800 matches across four sports. It focuses on insight extraction with hallucination detection, not outcome prediction — [arXiv 2604.04947](https://arxiv.org/html/2604.04947v1)
- **Verified:** LLM-SoccerArena benchmarks LLMs on real-world sports predictions. Results were not read — [arXiv 2607.24573](https://arxiv.org/pdf/2607.24573)

### Inferences
- **Inference:** The literature supports using LLMs as extractors that turn text into structured fields, not as predictors, and only where the structured data does not already exist. In F1, most upgrade, penalty and PU information already exists in official FIA documents, so news-derived features are likely to add little beyond them.

### Gaps
- No F1-specific published evaluation of news or LLM features was found.
- Quantitative results of the ICDMW 2025 soccer paper and LLM-SoccerArena were not obtained.
