# reddit-polarization-lab

Structural measures of political polarization on a Reddit user interaction graph. Users are labelled left or right from the subreddits they post in. The code then measures how much the two groups interact, runs counterfactual edge-rewiring experiments and simulates bounded-confidence opinion dynamics on the graph.

![Pipeline from Reddit dump to ideology labels, political subgraph, metrics, rewiring and opinion dynamics, with the reported results](docs/diagram.png)
*How it works, as of 17 Dec 2026. Source: [docs/diagram.html](docs/diagram.html).*

## Results

The graph is built from the top 3,000,000 user pairs by interaction count, which gives 1,150,632 users. The political subgraph has 14,172 users (7,011 left, 7,161 right) and 21,310 edges. All numbers below are for that subgraph and come from `scripts/compute_metrics.py` or the tables in `results/logs/`.

| Metric | Value |
|---|---|
| Ideology assortativity | 0.759 |
| Cross-group share of edges | 0.119 (echo index 0.881) |
| Louvain modularity | 0.736 |
| Modularity of the left/right split | 0.387 |

The left/right modularity is computed on the undirected, weighted political subgraph (`modularity_partition` in `analysis/metrics.py`, 0.3866 in `notebooks/03_polarization_metrics.ipynb`). The rewiring experiment uses its own directed version, so its baseline row in `results/logs/rewiring_results.csv` reads 0.361; only the changes across that table compare.

- Communities (`results/logs/community_stats.csv`): Louvain finds 7,565 communities with mean ideological purity 0.993. Most of them (7,471) have one or two members, which makes them pure by construction. Weighted by size, purity is 0.925. The 24 communities with at least 10 members have mean purity 0.81, and 6 of them exceed 90%.
- Sentiment (`scripts/sentiment_analysis.py`): mean sentiment per interaction is +0.016 within groups and -0.027 across groups (Mann-Whitney p < 0.001). The spread is about 0.3, so the gap is small.
- Rewiring (`results/logs/rewiring_results.csv`): adding new cross-group edges equal to 10% of all edges (2,131 edges) lowers the echo index by 9.1%. Removing 10% of the existing 2,533 cross-group edges (253 edges) raises it by 1.2%. Per edge the effect is similar: 2.8 to 4.1 × 10⁻⁵ per added edge and 4.2 to 4.5 × 10⁻⁵ per removed edge across all fractions tested. So de-polarizing the graph takes no more structural effort than polarizing it; there are simply far fewer cross-group edges to remove.
- Opinion dynamics (`results/logs/opinion_dynamics.csv`): with seed 42, boosting cross-group neighbours 3× in the feed lowers the final group distance from 1.396 to 1.390. Over seeds 0 to 3 and 42 the difference ranges from -0.006 to +0.006, so the simulation shows no consistent effect of the feed change.

`REPORT.md` has the longer write-up.

## Data

The Reddit data is not in the repository. The pipeline expects three CSV files in `data/raw/`:

| File | Columns used |
|---|---|
| `submissions.csv` | `author`, `subreddit` (`score` is kept if present) |
| `user_relations.csv` | `source_author`, `target_author`, `interaction_count`, `sentiment_sum` |
| `users.csv` | loaded but not used; the pipeline only warns if it is missing |

The original run used a public Reddit dump with 12,670,489 submissions, 85,910,259 user-pair relations and 6,562,881 users. The CSVs are read whole with pandas, so a dump of that size needs a lot of RAM.

Ideology labels come from `subreddit_labels.yaml`, a hand-written map from subreddit to left, right, general or non-political. A user gets a left or right label when at least 60% of their posts in political subreddits (left, right or general) fall on that side.

Preprocessing writes `activity_labelled.parquet`, `user_labels.parquet` and `bundle.pkl` (the pickled graphs) to `data/processed/`. Every analysis script reads `data/processed/bundle.pkl`.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/Matteo404404/reddit-polarization-lab.git
cd reddit-polarization-lab
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"      # or ".[dev]" for Jupyter as well
pytest -q
```

The tests use a small hand-built graph and need no data.

## Run

From the repository root, after placing the CSVs in `data/raw/`:

```bash
python scripts/preprocess_3csv.py --raw data/raw/ --out data/processed/ --labels subreddit_labels.yaml
python scripts/compute_metrics.py        # prints the metrics table above
python scripts/make_figures.py           # metrics summary, edge breakdown, network sample, degree distribution
python scripts/community_analysis.py     # Louvain communities and purity
python scripts/bridge_users.py           # users with high betweenness and cross-group exposure (shown as "user 1", "user 2", ...)
python scripts/sentiment_analysis.py     # within- vs cross-group sentiment
python scripts/rewiring_experiment.py    # diversify / homophilize counterfactuals
python scripts/opinion_dynamics.py       # bounded-confidence simulation; --seed N for other seeds
```

Figures go to `results/figures/` and tables to `results/logs/`. Only the aggregate tables are tracked. The per-user tables (`bridge_users.csv`, `community_membership.csv`, `edge_sentiment.csv`) contain Reddit usernames and are ignored. Louvain is not seeded in `community_analysis.py`, so community counts vary slightly between runs.

The notebooks in `notebooks/` (01 data, 02 networks, 03 metrics, 04 rewiring and opinion dynamics) cover the same steps interactively and save the `nb0*` figures.

## Layout

```
src/reddit_polarization/
  data/          CSV loading, filters, subreddit and user labelling
  graphs/        graph construction and node attributes (bridge scores)
  analysis/      assortativity, cross-cutting share, echo index, modularity
  experiments/   rewiring and opinion dynamics
  viz/           plotting helpers
scripts/         pipeline steps listed above
notebooks/
results/         figures and aggregate tables
subreddit_labels.yaml
tests/
```

## Limits

- Ideology is a binary label inferred from a hand-picked list of subreddits. Users outside that list are not labelled, and political users are under 1% of all users.
- The graph keeps only the 3 million strongest user pairs, and it is a single snapshot with no time dimension.
- The user-subreddit bipartite graph (`G_bip`) is built empty in the current pipeline.
- Opinion dynamics start from binary labels plus noise, not from measured opinions.

## License

MIT. See [LICENSE](LICENSE).
