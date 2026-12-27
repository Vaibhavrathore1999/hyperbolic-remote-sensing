"""Metrics used by the multi-dataset visual and semantic case studies."""
import numpy as np


def per_class_accuracy(truth, prediction, classes=None):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    labels = np.asarray(classes if classes is not None else np.unique(truth))
    values = [np.mean(prediction[truth == label] == label) for label in labels if np.any(truth == label)]
    return float(np.mean(values))


def ranked_retrieval_metrics(query_labels, gallery_labels, ranking, ks=(1, 5, 10)):
    """Exact-class retrieval metrics for a complete or truncated ranking."""
    query_labels = np.asarray(query_labels)
    gallery_labels = np.asarray(gallery_labels)
    ranking = np.asarray(ranking)
    found = gallery_labels[ranking]
    relevant = found == query_labels[:, None]
    totals = np.bincount(gallery_labels, minlength=int(gallery_labels.max()) + 1)[query_labels]
    if np.any(totals == 0):
        raise ValueError("Each query class must occur in the gallery")
    output = {}
    for k in ks:
        if k > ranking.shape[1]:
            raise ValueError("Requested k exceeds ranking width")
        output[f"precision@{k}"] = float(relevant[:, :k].mean())
        output[f"recall@{k}"] = float((relevant[:, :k].sum(1) / totals).mean())
        output[f"hit@{k}"] = float(relevant[:, :k].any(1).mean())
    cumulative = np.cumsum(relevant, axis=1)
    precision = cumulative / (np.arange(relevant.shape[1]) + 1)
    output["map"] = float(((precision * relevant).sum(1) / totals).mean())
    return output


def class_ranking_metrics(truth, ranking, ks=(1, 5)):
    """Image-to-class semantic retrieval; every query has one relevant prototype."""
    truth, ranking = np.asarray(truth), np.asarray(ranking)
    matches = ranking == truth[:, None]
    if not matches.any(axis=1).all():
        raise ValueError("Class ranking must include the true class")
    ranks = matches.argmax(1) + 1
    output = {"mrr": float(np.mean(1 / ranks)), "mean_rank": float(np.mean(ranks))}
    for k in ks:
        output[f"semantic_recall@{k}"] = float(np.mean(ranks <= k))
    return output


def paired_bootstrap_interval(frame, metric, baseline, contender, group="split_id",
                              geometry="geometry", samples=10000, seed=2026):
    """Paired percentile interval over dataset splits after averaging other repeats."""
    means = frame.groupby([group, geometry], as_index=False)[metric].mean()
    table = means.pivot(index=group, columns=geometry, values=metric).dropna()
    if baseline not in table or contender not in table:
        return {"mean_difference": np.nan, "low": np.nan, "high": np.nan, "splits": 0}
    differences = (table[contender] - table[baseline]).to_numpy()
    if len(differences) < 2:
        return {"mean_difference": float(np.mean(differences)), "low": np.nan,
                "high": np.nan, "splits": len(differences)}
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(samples, len(differences)), replace=True).mean(1)
    low, high = np.quantile(draws, [.025, .975])
    return {"mean_difference": float(differences.mean()), "low": float(low),
            "high": float(high), "splits": len(differences)}
