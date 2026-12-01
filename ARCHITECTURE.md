# Architecture

1. Split at the global 80th-percentile rating timestamp. Sample up to 20,000 users with pre-cutoff history using seed 42. Train on their earlier ratings and hold out their later ratings for movies in the training catalog.
2. Build sparse binary positive-feedback vectors (ratings of four stars or above). User CF weights likes from the 40 nearest users by cosine similarity. Item CF aggregates cosine similarity to items the user liked. Content uses cosine similarity of TF-IDF genre vectors and a preference profile.
3. Normalize each component to its own maximum and blend with configurable weights. Exclude seen items. Resolve ties with training popularity and catalog order. New users rank by selected genres or fall back to training popularity.
4. Evaluate user CF, item CF, content and hybrid with Precision@10, Recall@10 and NDCG@10. Sample up to 200 eligible users with held-out positives using seed 42, ranking each across the unseen training catalog.
5. Streamlit loads the trusted local `artifacts/engine.joblib` and returns up to ten titles.

## Limitations

Evaluation covers a sampled warm-start cohort and excludes held-out films absent from training. Genre features are coarse. MovieLens terms apply to the dataset and derived artifacts, so the engine artifact should be regenerated locally.
