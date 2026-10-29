# Review of `NTCIR-19.tex`

Reviewed against the current 622-line draft on disk, the three dataset CSVs, all submission CSVs, the two named source PDFs, `EXPERIMENT_SUMMARY.md`, and the implementation scripts.

## (1) Data and argument errors

### Major errors

1. **The claimed seed-only comparison is false, and it carries too much of the research argument.** Lines 346--354 say that four “otherwise identical” RoBERTa-base runs “varied only the random seed” and produced 0.5644, 0.5841, 0.5936, and 0.6310. `EXPERIMENT_SUMMARY.md` shows that the 0.5644 run used seed 2026, batch size 4, and FP16; the other completed runs used batch size 8 and no FP16. These are not otherwise identical runs. They were also an internal 80/20 split of the 1,000-row training file, not “the original train/validation split” if that phrase means the official 1,000/1,000 partitions (`train_baseline.py`, lines 788--793). Therefore 0.0666 is not an identified seed effect. Lines 350--353 and 563--567 use that confounded range to justify cross-validation and to claim that a single split cannot distinguish the encoders; that conclusion is not established by these runs. Delete the causal comparison or describe the configurations honestly as heterogeneous preliminary runs. Do not call the range seed-to-seed variation.

2. **The field-weighted competition score leaks back into evaluation, contradicting lines 292--301.** The paper says, “The shared task's own field weighting is not used to evaluate anything in this paper.” Table `threshold_results` (lines 519--545) then ranks systems externally using exactly that field-weighted score, calls one system “best external,” and draws a held-out-performance conclusion from it. That is evaluative use, not merely use as a development-time selection criterion. Either remove this table and the associated rank argument, or label it strictly as a historical development diagnostic and stop using “best,” “performance,” or “held-out” language about those values. The clean test comparison is already in Table `tuning_effect` using the paper's chosen metrics.

3. **The external ranking stated at lines 541--545 is arithmetically wrong.** The best OOF system is three-backbone tuned (0.6414). Its external value, 0.6172, ranks **second**, not third: 0.6176 > 0.6172 > 0.6168 > 0.6117. The best external system is indeed third OOF. This sentence must be corrected even if the table remains.

4. **The threshold-tuning objective is described inaccurately.** Lines 468--469 and 477--479 say that coordinate ascent optimizes the field-weighted selection criterion. In `tune_thresholds.py`, lines 124--150, each task's biases are selected by maximizing that task's Macro-F1 independently; the 0.20/0.30/0.35/0.15 weights are used only afterward to aggregate the reported before/after values. Because the four parameter blocks are separable and all weights are positive, the fitted solution can also maximize the weighted sum, but the implementation never uses those weights to choose a bias. Say exactly that. More importantly, the green Macro-F1 row in Table `tuning_effect` is **not** “the objective the tuning was fitted to” (caption, lines 483--486): it is the unweighted mean of task Macro-F1, whereas the claimed selection criterion is field-weighted. Remove the green shading/objective claim.

5. **“14 free parameters” is mathematically wrong.** There are 14 stored class biases, but adding the same constant to all logits within any task changes no prediction. One degree per task is redundant, leaving 10 identifiable decision parameters: (2-1)+(3-1)+(4-1)+(5-1)=10. At lines 469--470, say “14 bias coordinates (10 effective degrees of freedom),” or fix one reference-class bias to zero and call the remaining ten free parameters.

6. **The text-length statistic is characters, not tokens.** Lines 142 and the competition report call the mean 208 “tokens” and say 25.6% exceed 256 tokens. The originating calculation in `train_baseline.py`, lines 769--774, is `len(item["data"])`, i.e. Python Unicode character count. Recomputing the training CSV gives mean 208.434 characters and 256/1,000 = 25.6% over 256 characters. The numerical values are right; the unit is wrong. This weakens the stated justification for a 384-token tokenizer limit. Replace “tokens” with “characters,” or recompute actual tokenizer lengths before retaining the token-based argument.

7. **The central method claims lack ablations.** The introduction says class weighting, multi-task learning, cross-validation, and heterogeneous ensembling address limited/imbalanced supervision, but the paper isolates only the last component on the test set (three-backbone raw versus RoBERTa-only). There is no matched unweighted-loss control, no single-task control, and no matched single-split versus CV control. Consequently the paper can describe the system, but cannot claim that class weighting or multi-task learning helped. Given the organisers' academic-value criterion, this is the largest experimental gap. A compact matched ablation table would add more research value than the leaderboard-calibration table.

8. **The ensemble interpretation exceeds the evidence.** Lines 406--409 say the 0.0083 overall gain “suggests that the heterogeneous ensemble mainly reduces dependence on a single backbone.” A single accuracy difference does not show what mechanism produced it. There is no prediction-disagreement, error-overlap, or variance analysis. Replace with the measured claim: “The three-backbone ensemble gains 0.0083 overall Macro-F1 over the RoBERTa-only ensemble.”

9. **The retrieval claim at line 579 misstates the VeriPromiseESG4K paper.** “Both VeriPromiseESG4K and ML-Promise report that retrieval-augmented generation is particularly useful for temporal and evidence-related reasoning” is too broad. VeriPromiseESG4K reports a large timeline gain (0.3090 to 0.4227), virtually no evidence-status gain (0.5969 to 0.5958 is a decrease), and only +0.0050 evidence-quality Macro-F1. Its abstract explicitly describes evidence-quality changes as marginal or mixed. Write: “VeriPromiseESG4K finds its clear RAG gain in timeline inference; ML-Promise reports benefits on some evidence-related settings.”

10. **Several causal explanations are presented as if the current experiments tested them.** At lines 419--421, rarity and lower agreement are associated with low evidence-quality performance, but neither establishes the cause. The sentence “the relative difference suggests that evidence-quality assessment involves finer semantic distinctions” is plausible commentary, not a result of this system study. At lines 577--579, “performance appears to be strongly affected by extreme class imbalance and semantic subtlety” is likewise not isolated by an ablation. Use “is consistent with” and explicitly distinguish hypotheses from tested factors.

11. **“F1 is zero by construction rather than by a decision boundary the model placed badly” is incorrect rhetoric.** Lines 426--428 show that the ensemble never predicts `Misleading`; that is an outcome of its scores and decision rule. It is not an unavoidable construction artifact. Replace with: “The ensemble never predicts `Misleading`, yielding F1 = 0 for that class.”

12. **The claim that only Table `test_results` uses the official test set is false.** Line 588 says, “Only Table `test_results` is measured on the official test set.” Tables `eq_confusion` and `tuning_effect` are also computed on that test set. Narrow the statement to the intended point, e.g. “The backbone comparison in Table 3 is cross-validated; the system rows in Table 4 are test-set results.”

13. **The OOF-to-external table does not provide the controlled tuning comparison that the surrounding prose implies.** Three of its four rows change both backbone composition and tuning status. Only the two three-backbone rows form a tuned/raw pair, and on the public score their difference is 0.0004 (0.6172 versus 0.6176). Lines 513--545 should not generalize a “same pattern” from four heterogeneous submissions.

14. **The reported local tuning range is loose for the system actually analyzed.** The three-backbone values in Table `threshold_results` give 0.6414 - 0.6323 = 0.0091, not a value inside 0.010--0.015 as stated at line 473. “Approximately 0.01” is defensible; the range as written is not the precise result for this system.

15. **Micro-F1 and weighted F1 aggregation are not defined.** Reproduction shows that the paper's “overall” Micro-F1 and weighted F1 are the unweighted means of the four task-level Micro-F1 and support-weighted F1 values. Lines 369--371 define only overall Macro-F1. Because the tasks have different label spaces, the aggregation convention must be stated explicitly.

### Direct numerical audit

All 2,000 IDs match one-to-one between gold and every submission. Using each gold task's complete label set and `zero_division=0`, I obtain:

| System | Overall Macro | Micro | Weighted | PS | ES | EQ | VT | Joint exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RoBERTa-only raw | 0.6516777 | 0.7623750 | 0.7583402 | 0.8078631 | 0.6993919 | 0.4519741 | 0.6474817 | 0.5005 |
| Three-backbone tuned | 0.6627698 | 0.7641250 | 0.7626937 | 0.8191417 | 0.7132466 | 0.4641829 | 0.6545081 | 0.4880 |
| Three-backbone raw | 0.6599668 | 0.7718750 | 0.7674157 | 0.8169691 | 0.7136384 | 0.4616780 | 0.6475818 | 0.5130 |

- Every ordinary value in Table `test_results` rounds correctly to the displayed four decimals.
- Every relative-change value in its two shaded rows rounds correctly to one decimal. The raw-versus-RoBERTa VT change is +0.01547%, correctly shown as +0.0% at one decimal, though the presentation makes a real but negligible increase look exactly flat.
- The absolute claims +0.1018 for both PS and EQ, +0.0083 overall over RoBERTa, and +0.0001 for VT all reproduce.
- The evidence-quality confusion matrix reproduces exactly: rows `[973,78,0,55]`, `[105,73,0,48]`, `[2,1,0,0]`, and `[181,71,0,413]`. The recalls 0.880, 0.323, 0.000, and 0.621 are correct.
- The timeline paragraph also reproduces: 688 errors; 154 `already` to `between_2_and_5_years`; 114 in reverse; recalls 0.668, 0.500, 0.650, 0.719, and 0.600 in label order.

There are two rounding errors in Table `tuning_effect` because the percentages appear to have been calculated from already-rounded display values:

- Micro-F1: full precision gives 0.00775 / 0.771875 = **1.00405%**, which rounds to **1.00%**, not 1.01%.
- Weighted F1: full precision gives 0.0047219901 / 0.7674157327 = **0.61531%**, which rounds to **0.62%**, not 0.61%.

Macro-F1 (0.42472% -> 0.42%) and joint exact match (4.87329% -> 4.87%) are correct.

The three backbone aggregates computed from the displayed three-decimal task values are also correct:

- RoBERTa: (0.809+0.599+0.697+0.462)/4 = 0.64175 -> 0.642.
- MacBERT: (0.800+0.592+0.683+0.445)/4 = 0.63000 -> 0.630.
- DeBERTa: (0.785+0.532+0.680+0.440)/4 = 0.60925 -> 0.609.

The split sizes, training settings, Table II label percentages as printed, and Table III alpha values match their named sources. One underlying rounding caveat should be disclosed: the CSVs contain 78 `within_2_years` labels among 4,000 rows, exactly 1.95%. The paper copies Table II's 1.9%; conventional decimal rounding to one place would be 2.0%. Reporting “78/4,000 (1.95%)” avoids inheriting that ambiguity.

## (2) AI-written tone

These are specific remaining cases, not a general complaint about the prose.

1. Lines 103: **“We refer readers to the task overview paper for the detailed task motivation, annotation scheme, dataset construction procedure, and official evaluation protocol.”** This is stock deferral plus a four-item list. Replacement: “The task overview defines the annotation scheme and evaluation protocol [citation].”

2. Lines 105: **“From a modeling perspective, the task presents several challenges. The amount of labeled data is limited, while the label distributions are highly imbalanced and some minority classes contain only a few examples.”** Generic throat-clearing; the next sentence contains the evidence. Replacement: “The 2,000 labeled development instances are highly imbalanced: the merged data contain only two `Misleading` and 34 `within_2_years` cases.”

3. Lines 107: **“To address these issues, we adopt... We merge... We further fine-tune...”** This three-sentence method inventory repeats the abstract and the Method section. Replacement: “We train four-head models for three encoders in five-fold cross-validation and average all 15 checkpoints.”

4. Lines 175--176: **“Figure 1 shows the system at its two levels: a single multi-task model, and the cross-validated ensemble built around it.”** It says only that the figure is a figure. Delete it; the caption already does this.

5. Line 260: **“Table 2 summarizes the main training settings for the three backbone models.”** Pure navigation immediately before a self-explanatory table. Delete it.

6. Lines 292--301: **“Throughout this paper... We use it for every evaluative comparison... so that... The shared task's own field weighting is not used to evaluate anything...”** Defensive repetition, and the last claim is contradicted later. Replacement: “Overall Macro-F1 is the unweighted mean of the four task Macro-F1 scores. We reserve the field-weighted competition score for checkpoint selection.” Then make the rest of the paper obey it.

7. Lines 356--361: **“The consistent ordering across the three backbones suggests that these differences are primarily task-dependent rather than specific to one encoder.”** “Consistent... suggests... primarily” dresses a three-row observation as a causal conclusion. Replacement: “All three backbones have the same task ranking: PS > ES > VT > EQ.”

8. Lines 406--409: **“The small overall gain suggests that the heterogeneous ensemble mainly reduces dependence on a single backbone.”** An adverbial mechanism claim without a measurement. Replacement: “Adding MacBERT and DeBERTa raises overall Macro-F1 from 0.6517 to 0.6600.”

9. Lines 419--421: **“One important factor is... Although the agreement remains high in absolute terms, the relative difference suggests...”** This is a hedge stack around an unsupported explanation. Replacement: “Evidence quality has the lowest alpha (0.940) and only two `Misleading` training examples. These observations motivate, but do not prove, the ambiguity and scarcity hypotheses.”

10. Lines 426--428: **“its F1 is zero by construction rather than by a decision boundary the model placed badly.”** Anthropomorphic and argumentative. Replacement: “The ensemble makes no `Misleading` predictions, so class F1 is 0.”

11. Lines 547--553: **“These results suggest... may lead to... This interpretation is consistent with prior findings...”** Three layers of hedging around four leaderboard submissions. Replacement: “The four submissions do not preserve the OOF ranking. Prior work reports analogous split and seed sensitivity [citations], but these four points cannot estimate its magnitude here.”

12. Lines 577--579: **“The consistent difficulty... suggests that the remaining challenge is not solely a matter of model capacity. Instead, performance appears to be strongly affected...”** A polished contrast substitutes for an ablation. Replacement: “EQ is lowest for all five systems in Table 4. The present experiments do not separate the effects of imbalance, annotation ambiguity, and model capacity.”

13. Lines 607--615 repeat the abstract almost sentence for sentence. Shorten the conclusion to the actual decision and finding: “The raw 15-checkpoint ensemble scores 0.6600 overall Macro-F1. Threshold biases add 0.0028 Macro-F1 but reduce Micro-F1, weighted F1, and joint exact match, so the submitted system uses raw probability averaging.”

## (3) Figure and table captions

- **Figure 1, architecture (lines 214--216): right length.** It identifies both panels and the ensemble rule. “None is discarded on the basis of its score” is an argumentative detail already covered in the body and could be cut if space is tight, but the caption stands alone.

- **Table 1, example instance (lines 151--152): right length.** The ID, split, and status of the labels are enough; the fields in the table do the rest.

- **Table 2, training settings (line 264): right length, barely.** The table is self-explanatory. If the float moves away from the setup paragraph, add “used in five-fold CV”; otherwise do not expand it.

- **Table 3, backbone CV (lines 305--307): right length.** It states the data, metric, and non-obvious aggregate convention without repeating the result discussion.

- **Table 4, official test results (line 375): too long.** It contains dataset size, provenance, metric definition, shading semantics, and four abbreviation expansions in one caption. Keep the standalone essentials and cut the rest: “Official 2,000-instance test results. Baselines are from Table IV of [citation]; overall Macro-F1 is the unweighted mean across PS, ES, EQ, and VT. Shaded rows show relative change for the raw ensemble.” Expand the abbreviations in a table note or body once.

- **Table 5, evidence-quality confusion matrix (lines 432--433): right length.** It specifies dataset, system, task, and row orientation. No expansion needed.

- **Table 6, tuned versus raw (lines 483--486): wrong content and slightly too long.** Cut “the shaded green row is the objective the tuning was fitted to,” because it is false. The caption is also missing the definition of `Change`. Use: “Tuned versus raw three-backbone ensemble on the official test set. Joint exact match requires all four fields to be correct; Delta is tuned minus raw, and Change is relative to raw.” Do not color the Macro-F1 row as the fitted field-weighted objective.

- **Table 7, local/external selection scores (lines 519--522): right length but conceptually unsafe.** If retained, “external” must be “public leaderboard,” and the caption should explicitly say this is the competition's development-time selection score, not an evaluation metric adopted by the paper. The current caption otherwise stands alone.

## (4) What is missing

The page budget is tight. Do not import figures merely because they already exist in the competition report.

- **Training curves: padding.** They would show epoch selection but would not repair the missing method ablations or support the main test-set claims. Omit.

- **Per-backbone CV bar charts: padding.** Table 3 conveys the same nine comparisons more precisely and in less space. Omit.

- **Per-task Macro-F1 comparison chart: padding.** Tables 3 and 4 already expose the task ordering. A chart would restate them.

- **Four-task confusion matrices: mostly padding.** The paper now includes the one matrix that matters to its bottleneck argument (`evidence_quality`) and gives exact timeline error counts in prose. Promise-status and evidence-status matrices add little. A full timeline matrix could support that subsection, but not enough to justify its space at seven pages.

- **OOF-versus-leaderboard calibration plot: padding and potentially misleading.** It has only four heterogeneous submissions, only one controlled tuned/raw pair, and the current table already shows all four points. A regression-looking plot would imply more calibration evidence than exists. If space must be recovered, remove the table too and keep one sentence about the controlled three-backbone pair.

- **Per-class F1 breakdown for evidence quality: materially useful, but integrate it rather than add another figure.** This directly explains why an aggregate EQ Macro-F1 of 0.4617 is low. The recomputed raw-system class F1 values are Clear 0.8221, Not Clear 0.3252, Misleading 0.0000, and N/A 0.6994. Replace the confusion matrix's `Recall` column with `F1`, or add a compact F1 column; do not add the report's separate chart. This is the only omitted report visualization whose information materially strengthens the current argument.

The highest-value missing experiment is not one of those figures: add a compact, matched ablation for class weighting and/or multi-task versus single-task training. Without it, the paper remains much closer to a well-documented competition system report than to a study that demonstrates why its methodological choices work.
