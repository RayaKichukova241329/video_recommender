# TikTok-style video recommender

Recommender Systems elective, Applied Data Science & AI, Breda University of Applied Sciences.
Author: Raya Kichukova

This project implements a recommender that returns a ranked top-10 of videos for each user, addressing the question
of which videos should appear at the top of the feed. It follows the **retrieval → ranking → reordering** pipeline
described in the course material (Day 4, Section 2) and is evaluated offline with NDCG@10 and Recall@10 against a
popularity baseline, complemented by coverage, diversity and novelty.

> **Note:** the dataset is synthetic; user behaviour was generated from predefined assumptions. The results
> therefore demonstrate recommender-system methodology rather than performance on a real platform.

---

## 1. Installation and usage

Requirements: [uv](https://docs.astral.sh/uv/) and Python 3.12 (pinned in `.python-version`).

```bash
uv sync                                   # creates .venv with the exact versions from uv.lock
uv run --with jupyter jupyter lab         # alternatively, open the notebooks in VS Code with the .venv kernel
```

The notebooks are run from top to bottom, in this order:
1. `notebooks/exploration.ipynb`: exploratory analysis of the dataset
2. `notebooks/recommender.ipynb`: temporal split, baselines, pipeline, comparison models (standalone and inside the pipeline), uncertainty analysis and final results

**Data:** the files `users.csv`, `videos.csv` and `interactions.csv` are expected in `data/`. They are provided in the
course repository: https://github.com/BredaUniversityADSAI/Yr3ElectivesStudyMaterial/tree/main/RecommenderSystems

All results are reproducible: random seeds are fixed, ALS and BPR run single-threaded, and ties are broken by video identifier.

## 2. Repository structure

```
data/                         users.csv, videos.csv, interactions.csv
notebooks/exploration.ipynb   exploratory data analysis
notebooks/recommender.ipynb   execution and interpretation of the pipeline
src/data.py                   data loading, temporal split, relevance labels (D1–D3)
src/metrics.py                Recall@k, NDCG@k, coverage, diversity, novelty, bootstrap
src/models.py                 popularity, random, ALS retrieval, reordering, item-based kNN, BPR
src/ranking.py                ranking features and the logistic-regression ranker
pyproject.toml, uv.lock       dependencies
final_top10.csv               final top-10 per evaluated user (output of the ALS pipeline)
```

The notebooks only execute and interpret; the pipeline itself is implemented in `src/`, so that every model is
evaluated with identical code.

## 3. Data

| File | Rows | Content |
|---|---|---|
| users.csv | 500 | gender, age, country, preferred categories (2–4 of 11), activity level |
| videos.csv | 1,000 | creator, category (11), hashtags, length, upload date, platform-wide views and likes |
| interactions.csv | 54,485 | user, video, timestamp (2025), position in session, watch time, completion rate, interaction type (view, like, skip, share, comment), reaction flags |

Main findings of the exploratory analysis:
- All feedback is **implicit**: preferences are inferred from behaviour, as the dataset contains no ratings. Even a like is a one-sided approval without a corresponding dislike, so the data is predominantly **one-class**: an unobserved video represents missing information, not dislike.
- Active reactions are infrequent (likes 14.4%, shares 2.5%, comments 1.6% of interactions), whereas the completion rate is available for every interaction.
- Completion rate does not depend on video length in this dataset (correlation −0.003).
- User activity is right-skewed (5 to 513 interactions, median 64), and interactions are evenly distributed over the year, without a time trend.
- Only 8.2% of the user–video matrix is filled (sparsity), and 9,386 user–video pairs occur more than once.
- 96% of engaged interactions fall within a user's stated preferred categories, which indicates that the synthetic behaviour was generated from these preferences.

## 4. Pipeline

```
user ─► 1. Retrieval   ALS embeddings (Hu, Koren & Volinsky, 2008) → 100 unseen candidates
     ─► 2. Ranking     logistic regression on 10 features → candidates ordered by P(relevant)
     ─► 3. Reordering  at most 3 videos per category → final top-10
```

- **Retrieval:** implicit ALS learns an embedding of 16 dimensions per user and per video from confidence-weighted interactions (D5); the score is the dot product of the two embeddings. Users without training history receive the popularity ranking.
- **Ranking:** the ranking stage combines collaborative and content-based signals, which makes the pipeline a hybrid recommender (Day 4). The ten features are: the retrieval score (in the final pipeline the ALS score), membership of the category in the user's stated preferences, the user's share of engagement in the category (full history and last 30 days), share of engagement with the creator, hashtag overlap, skip rate in the category, popularity, engagement rate of the video, and difference from the user's typical video length. The model is trained on a reconstruction of the test situation one month earlier: ALS trained on January–September generates candidates, which are labelled with their relevance in October.
- **Reordering:** the ranked list is traversed from the top, and a video is skipped if its category already appears three times in the top-10.

## 5. Evaluation setup

- **Temporal split (D2):** training January–October 2025, test November–December 2025. A random split would expose the model to future behaviour during training (Day 5, Section 4).
- **Validation:** all settings (ALS factors and α, number of kNN neighbours, BPR factors and learning rate, ranker training, reordering cap) were selected on a second split (training January–September, validation October). The test set was used only for the final evaluation.
- **Tuning criterion per stage (D9):** each stage is tuned on its own task. A retrieval stage is tuned on Recall@100, because its task is to include the relevant videos among the 100 candidates; the order within the candidates is irrelevant, as the ranking stage reorders them. A model that produces the final top-10 itself is tuned on NDCG@10. 
- **Relevance (D1, D3):** see the design decisions below. The test set contains 2,066 relevant user–video pairs for 256 users.
- **Metrics:** Recall@10 and NDCG@10 (required); Recall@100 for the retrieval stage, as the ranking stage can only reorder the retrieved candidates (a relevant video missing from the candidates can never reach the top-10); coverage, diversity (1 − intra-list category similarity) and novelty (mean −log₂ popularity) beyond accuracy. All metrics are computed per user and averaged over users, so that highly active users do not dominate.
- **Verification:** the metric implementation reproduces manually calculated examples (for instance, two relevant videos at positions 9 and 10 yield NDCG@10 = 0.362).
- **Uncertainty:** a bootstrap over test users (1,000 resamples); a difference between two models is only reported as such when its 95% interval excludes zero.

## 6. Results

All configurations on the test period (November–December 2025, 256 users), grouped by retrieval method and stage.
"Plain" denotes the collaborative model on its own; "+ ranking" adds the ranking stage; "+ reorder" adds the category cap.

| Model | Stage | Recall@10 | NDCG@10 | Coverage | Diversity | Novelty |
|---|---|---|---|---|---|---|
| Random | – | 0.0065 | 0.0057 | 0.922 | 0.907 | 4.47 |
| Popularity (baseline) | – | 0.0150 | 0.0141 | 0.038 | 0.612 | 2.89 |
| ALS | Plain | 0.0592 | 0.0459 | 0.621 | 0.508 | 3.28 |
| ALS | + ranking | 0.0752 | 0.0526 | 0.458 | 0.417 | 4.08 |
| **ALS (final system)** | **+ ranking + reorder** | **0.0665** | **0.0512** | 0.474 | 0.783 | 4.01 |
| Item-based kNN | Plain (10 neighbours) | 0.0677 | 0.0485 | 0.473 | 0.572 | 3.42 |
| Item-based kNN | + ranking (100 neighbours) | 0.0760 | 0.0594 | 0.416 | 0.371 | 3.85 |
| Item-based kNN | + ranking + reorder | 0.0657 | 0.0582 | 0.410 | 0.791 | 3.96 |
| BPR | Plain | 0.0656 | 0.0499 | 0.676 | 0.470 | 3.37 |
| BPR | + ranking | 0.0789 | 0.0561 | 0.405 | 0.371 | 4.33 |
| BPR | + ranking + reorder | 0.0555 | 0.0461 | 0.436 | 0.772 | 4.29 |

Retrieval stage, Recall@100 on the test period: popularity 0.127, ALS 0.519, BPR 0.537 (random selection approximately 0.105).

**Interpretation:**
- **All personalised models and pipelines outperform popularity** with statistical confidence: all bootstrap difference intervals lie above zero (for example, +0.021 to +0.044 NDCG@10 for ALS only).
- **The accuracy differences between the personalised models are not statistically significant**, neither for the standalone models nor for the full pipelines: all difference intervals include zero. The smallest overlaps with zero occur for Item-kNN + ranking on NDCG@10 (−0.003 to +0.029 against ALS only) and BPR + ranking on Recall@10 (−0.002 to +0.043), which is indicative but not conclusive.
- **The ranking stage improves every retrieval method** (NDCG@10: ALS 0.046 → 0.053, BPR 0.050 → 0.056, kNN 0.049 → 0.059; for kNN, part of this difference stems from the change from 10 to 100 neighbours). Once the ranking features are added, the choice of retrieval method matters little.
- **Reordering** raises diversity to 0.77–0.79 in all three pipelines. For the final ALS pipeline, the accuracy cost lies within the uncertainty (NDCG@10 −3%, as the first three positions are never altered); for BPR the cost is considerably larger (NDCG@10 −18%, Recall@10 −30%).
- **Personalisation reduces popularity bias** at platform level (coverage from 4% to 41–68%), but narrows individual lists; the ranking stage makes lists more concentrated still (overspecialisation), which motivates the reordering stage.

The notebook additionally visualises NDCG@10 per method and stage with 95% bootstrap intervals, and the accuracy–diversity trade-off of the category cap per pipeline.

## 7. Comparison models

| | Family | Principle | Reference |
|---|---|---|---|
| ALS | collaborative, model-based | learned embeddings fitted to a confidence-weighted matrix | Hu, Koren & Volinsky (2008) |
| Item-based kNN | collaborative, **memory-based** | videos are similar when engaged with by the same users; no parameters are learned | Sarwar et al. (2001) |
| BPR | collaborative, model-based | same model structure as ALS, trained on pairs: an engaged video should be ranked above a non-engaged one | Rendle et al. (2009) |

All three models receive the same interaction data, so that the comparison isolates the method. The comparison is carried out at two levels:

1. **Standalone:** each collaborative model produces a top-10 on its own (rows "Plain").
2. **Inside the pipeline:** item-based kNN and BPR replace ALS as the retrieval stage of the same pipeline. This is a controlled comparison: only the retrieval method changes, while the features, the ranking model, the training procedure and the category cap remain identical. The ranking model is retrained for each retrieval method, as its weights depend on the candidates that method supplies. Applied to ALS, the pipeline function reproduces the results of the main pipeline exactly, which verifies the implementation.

Observations:
- **Standalone,** item-based kNN scored slightly higher than ALS, although not significantly. A plausible explanation is that, with 1,000 videos and approximately 50 training interactions per video, similarities between videos can be estimated directly and reliably (Day 2, Section 2). For catalogues of millions of videos, learned embeddings are generally preferred. As a standalone model, kNN was tuned on NDCG@10 and ALS and BPR on Recall@100 (D9), which gives kNN a slight advantage at this level.
- **BPR** achieved accuracy comparable to ALS, although the `implicit` implementation ignores the confidence weights and only uses whether a pair is present. The weighting scheme (D5) therefore did not provide a measurable advantage.
- **Inside the pipeline,** the three methods lie close together (NDCG@10 0.053–0.059, Recall@10 0.075–0.079), and all differences fall within the uncertainty. In all three rankers, stated category preference is by far the strongest feature (+1.22 to +1.48), followed by the category skip rate (−0.35 to −0.48). Most of the performance therefore stems from the ranking stage rather than from the retrieval method.
- **The retrieval score** receives a modest weight for ALS (+0.16) and kNN (+0.14), but hardly any for BPR (+0.03). A likely explanation is that BPR is trained only to order videos within one user's list, so its scores are not comparable across users, whereas the ranking model is a single logistic regression over the candidates of all users. BPR therefore contributes mainly through which videos enter the candidate list.
- None of the collaborative models can recommend videos without training interactions (74 relevant test videos), which reflects the item cold-start problem.

## 8. Design decisions

| # | Decision | Choice | Rationale |
|---|---|---|---|
| D1 | Definition of relevance | relevance 2 for a like, share or comment; relevance 1 for a completion rate ≥ 0.8 without a skip; highest value per user–video pair | Active reactions are infrequent (17% of interactions), and watching a video to the end is the main form of engagement in a feed. Graded NDCG (gain 2^rel − 1, Aggarwal, Section 7.5.3) values a reaction three times as highly as a completion, which is an explicit assumption. Recall treats relevance ≥ 1 as relevant. |
| D2 | Train/test split | cut-off on 1 November 2025 | Prevents data leakage; provides two test months, ten training months, and October as a validation month. |
| D3 | Previously seen videos | never recommended; pairs already seen in training are excluded from the test set (31.8% of relevant pairs) | The purpose of the feed is discovery. The system is evaluated only on what it is permitted to recommend, namely videos that are new to the user. |
| D4 | Popularity baseline | all training interactions, January–October | The strongest simple baseline. The `views` column was rejected because its measurement date is unknown and it may contain activity from the test period. |
| D5 | ALS confidence weights | per interaction: completion rate (0 for a skip) + 2 × liked + 1.5 × shared + 1 × commented, summed per pair; pairs consisting only of skips excluded; confidence = 1 + α × score | A like is the most direct expression of approval; a share may be ironic and a comment negative; repeated interactions accumulate. A skip is not evidence of interest, so the pair remains unobserved. Tuned values: 16 factors, α = 5. |
| D6 | Ranking features | the ten features listed in Section 4 | `activity_level` was excluded, as it is identical for all candidates of a user and cannot change the order (the hypothesis that more active users prefer less popular videos was not supported by the data). Demographic attributes were excluded as personal data; ALS already captures similarity between users from behaviour. |
| D7 | Reordering cap | at most three videos per category | Distinct bend in the trade-off curve on the validation month: reducing the cap from 4 to 3 lowers Recall@10 by 4% for +10% diversity, whereas reducing it from 3 to 2 lowers Recall@10 by 21% for +5%. |
| D8 | Comparison models | item-based kNN and BPR | Item-based kNN represents a different family (memory-based) and is described in a paper on the course reading list. BPR represents the same family with a different objective. Further tuning was not pursued, as the remaining differences lie within the uncertainty and additional tuning on a small validation month would risk overfitting. |
| D9 | Comparison inside the pipeline and tuning criterion | kNN and BPR also used as retrieval stage of the same pipeline; retrieval stages tuned on Recall@100, standalone top-10 models on NDCG@10 | The standalone comparison sets purely collaborative models against a hybrid pipeline; replacing only the retrieval stage makes the comparison controlled. Each stage is tuned on its own task: retrieval must include the relevant videos among the candidates, whereas the final list must rank them well. As retrieval stage, kNN performs best with 100 neighbours (validation Recall@100 0.518), against 10 neighbours for its standalone top-10. |

## 9. Responsibility (Day 4, Section 6)

**Popularity bias and feedback loops.** The popularity baseline exposes only 3.8% of the catalogue. A video that is never recommended receives no interactions and therefore remains unpopular, which constitutes a feedback loop. Personalisation weakens this effect (coverage 41–68%), but all collaborative models depend on past interactions: the 99 videos without training interactions (93 of which were uploaded after the cut-off date) effectively cannot be recommended, so new creators start without visibility. A production system requires a mechanism that gives new content exposure, such as content-based candidates or exploration.

**Narrowing of the feed.** Lists produced by ALS are already less diverse than the popularity list (0.51 against 0.61), and the ranking stage reduces diversity further (0.42), because recommending within a user's preferred categories yields the highest accuracy on this dataset. A system optimised for accuracy alone would therefore continue to show users more of the same content. The reordering stage counteracts this within each list (0.78), at an accuracy cost within the measurement uncertainty. It does not, however, improve platform-wide exposure (coverage and novelty remain unchanged), and offline evaluation cannot reveal the long-term effect of the feedback loop, as it only measures behaviour observed under the system that generated the data (Day 5, Section 1).

**Engagement as a proxy objective.** The definition of success in this project (D1) is itself engagement: likes, shares, comments and completed views. These are measurable proxies for the value a user derives, and the two can diverge: a completed view may not reflect genuine attention, a comment may be negative, and provocative or compulsive content can achieve high engagement without serving the user's interests. The weights (a reaction counted three times as highly as a completion) are assumptions, and their benefit could not be demonstrated, as BPR, which ignores them, performed comparably. Reporting coverage, diversity and novelty alongside accuracy and applying a diversity constraint reduce the reliance on engagement alone; a production platform would additionally require online measures of user satisfaction.

**Personal data.** Gender, age and country were deliberately not used as features.

## 10. Limitations

- Synthetic data: the stated preferences predict 96% of engaged interactions over a full year. Interests selected at sign-up exist on real platforms, but such a close match is unlikely; the results demonstrate methodology rather than real-world performance.
- A single temporal split: the bootstrap captures variation due to the selection of test users, not variation over time.
- 244 of the 500 users have no relevant activity in the test period and are not evaluated; 11 evaluated users have no training history and receive the popularity ranking.
- The model is fixed on 31 October, whereas preferences change during the test period. One top-10 list is evaluated for the full two months, and candidates may include videos uploaded later in that period.
- The validation month is small (179 users), so tuning results are noisy, as is visible in the kNN neighbourhood curve.
- The ranking features and the category cap were developed with the ALS pipeline, which may give ALS a slight advantage in the comparison inside the pipeline; the larger accuracy cost of the cap for BPR was not examined further.

## 11. Future work

- A content-based candidate source (category and hashtags) to reach new videos and users without history, for instance through their stated preferences.
- A similarity-based diversity penalty (Maximal Marginal Relevance) instead of a fixed cap.
- Exploration slots, evaluated with an online A/B test, since offline evaluation cannot measure their benefit.
- Online training, as in Monolith (Liu et al., 2022), so that the model adapts to changing preferences.
- Sequential models, such as SASRec (Kang & McAuley, 2018), that exploit the order of interactions within sessions.

## References
 
- Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. *2008 Eighth IEEE International Conference on Data Mining*, 263–272.
- Kang, W.-C., & McAuley, J. (2018). Self-attentive sequential recommendation. *2018 IEEE International Conference on Data Mining*, 197–206.
- Liu, Z., et al. (2022). Monolith: Real time recommendation system with collisionless embedding table. arXiv:2209.07663.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian personalized ranking from implicit feedback. *Proceedings of the 25th Conference on Uncertainty in Artificial Intelligence*, 452–461.
- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. *Proceedings of the 10th International Conference on World Wide Web*, 285–295.
