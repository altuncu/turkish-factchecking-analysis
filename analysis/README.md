# Comparative Fact-Checking Analysis Pipeline (v3)

Compares four groups of fact-checking sources: `TR-IFCN`, `TR-nonIFCN`, `TR-State` (DMM), and the English-language
reference group (labelled `EN-IFCN` in the pipeline outputs and `EN-FCN` in the paper and figures, since it comprises
members of the IFCN and/or EFCSN).

## Setup

```bash
python -m venv ../.venv
../.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Place `FACTurk.csv`, `FACTors.csv`, and `dmm.parquet` in `../data/` (see the top-level README).

## Run

```bash
PY=../.venv/Scripts/python.exe
# long steps, can run in parallel
$PY run_pipeline.py --precompute embeddings        # document embeddings (resumable store)
$PY run_pipeline.py --precompute language          # complexity, readability, depth, English POS
$PY run_pipeline.py --precompute export_tr         # Turkish documents for stanza
$PY tools/stanza_turkish_pos.py outputs_v3/cache/tr_docs_for_pos.parquet outputs_v3/cache/stanza_tr_pos.parquet boun 4
# transformer inference with OpenVINO (identical to PyTorch fp32 on validation samples)
$PY tools/ov_infer.py ner-en outputs_v3/cache/en_claims_for_ner.parquet outputs_v3/cache/ner_en_all_claims.parquet
$PY run_pipeline.py --precompute export_sentiment  # entities (full NER) + sentiment inputs
$PY tools/ov_infer.py sentiment outputs_v3/cache/sentiment_docs_input.parquet outputs_v3/cache/sentiment_all_docs.parquet
$PY tools/ov_infer.py sentiment outputs_v3/cache/sentiment_actor_input.parquet outputs_v3/cache/sentiment_actor_all.parquet
# full pipeline (uses the caches above)
$PY run_pipeline.py                                # analyses -> outputs_v3/tables/
$PY make_figures.py                                # figures  -> ../figures/
```

Turkish POS tagging uses stanza (UD Turkish BOUN model). OpenVINO runs the NER and sentiment models on an
integrated Intel GPU (fp32), about five times faster than PyTorch on the CPU (benchmarks: `tools/bench_sentiment.py`,
`tools/bench_openvino.py`); PyTorch on CPU or GPU gives the same results.

Each stage is cached in `outputs_v3/cache/stage_<name>.pkl`; delete a stage pickle to recompute it.
Model outputs (embeddings, NER, sentiment) are cached separately, so re-running a stage is cheap.
Claim embeddings are stored in `outputs_v3/claim_embeddings/`. After changing only the event settings,
`tools/recompute_event_windows.py` updates the event-window tables without refitting the topic model.
After changing the verdict normalisation, delete the `metadata`, `entities`, and `models` stage caches, run
`tools/refresh_overlap_verdicts.py`, and re-run the pipeline: the tool re-attaches the verdicts to the cached claim
pairs, which keeps them identical to the manually validated pairs (a fresh pair search can swap a few near-tied pairs).

Claims are lower-cased before encoding (`overlap.lowercase_claims`; Turkish rules for FACTurk and DMM claims), since
the encoder is case-sensitive and some sources write claims in title case. The precision of the claim matches is
computed from the manual annotations in `../validation/` with `tools/validation_precision.py`, which writes the
precision per combination of groups and by similarity band. `tools/validation_topup.py` drew the additional sample
annotated after the switch to lower-cased claims (`overlap_validation_annotation_topup.csv`): it stratifies the current
pairs by whether they were also matched before (`overlap_node_pairs_before_lowercasing.csv`), so that the earlier
annotations of retained pairs can be reused.

The topic model (BERTopic with HDBSCAN, `text.bertopic_min_topic_size`; optional `text.hdbscan_min_samples` and
`text.topic_reduce_outliers`, both unset in the reported model) leaves 42-53% of the documents as outliers.
`tools/topic_outlier_sensitivity.py` assigns every outlier to the topic with the most similar centroid and writes the
comparison with the main model to `outputs_v3/tables/topic_outlier_sensitivity.csv`. Event topics are identified by
keywords; topics whose top terms contain one of `text.event_exclude_terms` are excluded. `tools/sensitivity_checks.py` writes the sensitivity analyses reported in the paper (`outputs_v3/tables/sensitivity_*.csv`):
topic-adjusted models with reassigned outliers, sentiment polarity controlling for text length, length-robust MATTR and
person-mention rates, the comparison of TR-State with the dated groups restricted to 2022 onwards, and responsiveness to
claims with clusters built at a similarity of 0.90 (the 0.86 clusters remain the main, manually validated result).
UMAP can vary slightly between
runs even with a fixed seed, so a refit may differ marginally from the reported assignments
(`outputs_v3/tables/topic_document_assignments.csv`).

## Stages and modules

| Stage | Module | Content |
|---|---|---|
| metadata | `src/metadata_analysis.py` | production, verdicts |
| overlap_group / overlap_node | `src/semantic_analysis.py`, `src/overlap_analysis.py` | claim overlap (group- and node-level MNN pairs), responsiveness, verdict agreement |
| topics | `src/topic_analysis.py` | topics, topic drift, event windows |
| entities | `src/entity_analysis.py` | named entities, political-actor attention |
| language | `src/language_analysis.py` | complexity/readability, verification depth |
| sentiment | `src/sentiment_analysis.py` | sentiment and actor-directed tone |
| semantic | `src/semantic_clustering.py` | semantic similarity and clustering |
| models | `src/institutional_models.py` | adjusted group contrasts (M0–M2) |

Full-text analyses use all documents (title + full text; `src/documents.py`). A stratified English sample is used
only to fit the topic model (the remaining documents are assigned to the fitted topics). NER (all claims),
sentiment (all documents and all actor sentences), and the semantic metrics use the full corpus.

## Configuration

- `config/settings.json`: thresholds, sample sizes, models, events (`event_exclude_topics` lists topics whose top
  terms match event keywords only incidentally).
- `config/group_mapping.csv`: organisation-to-group mapping.
- `config/political_actors.csv`: government/opposition actor patterns (editable).

## Notes

- DMM `date_published` is the collection date, so TR-State is excluded from all temporal analyses.
- NER runs on claims; entities are then matched in full texts via a gazetteer (see `gazetteer_entities`).
  The Turkish claim NER output is cached in `outputs_v3/cache/ner_tr_claims_v2.csv`.
- Turkish POS and passive voice: stanza (`tools/stanza_turkish_pos.py`); English POS: NLTK perceptron tagger.
- The manual validation of semantic matches is in `../validation/` (`overlap_validation_annotation.csv`,
  `overlap_validation_precision.csv`).
