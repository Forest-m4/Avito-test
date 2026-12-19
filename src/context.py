import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from metrics import starts


def neighbors(vectors, price, age, pctr, seen, relevance):
    similarity = vectors @ vectors.transpose(0, 2, 1)
    diagonal = np.arange(price.shape[1])
    similarity[:, diagonal, diagonal] = -1
    nearest = similarity.argmax(2)
    gap = price[:, :, None] - price[:, None, :]
    age_gap = age[:, :, None] - age[:, None, :]
    closest = np.take_along_axis(gap, nearest[:, :, None], axis=2).squeeze(2)
    similar = similarity > 0.9
    score = pctr[:, None, :]
    viewed = seen[:, None, :]
    weights = np.exp((similarity - 0.95) * 28)
    mass = weights.sum(2) + 1e-8
    local = np.exp(-abs(gap) * 4)
    popularity = np.exp(score).clip(0.03, 20)
    return {
        "sim_max": similarity.max(2),
        "sim_seen": (similarity * viewed).max(2),
        "sim_w": weights.sum(2),
        "sim_price": closest,
        "sim_near": abs(closest),
        "density": local.mean(2),
        "dense_below": (local * (gap > 0)).mean(2),
        "dense_above": (local * (gap < 0)).mean(2),
        "pct_price": ((gap > 0) & similar).sum(2),
        "nlsim": similar.sum(2),
        "substitute": ((gap >= 0) & similar & (score > pctr[:, :, None])).sum(2),
        "diffsim": (weights * gap).sum(2) / mass,
        "diffabs": (weights * abs(gap)).sum(2) / mass,
        "simp": pctr - (weights * score).sum(2) / mass,
        "sim_age": (weights * age_gap).sum(2) / mass,
        "sim_cent": ((similarity - 0.75) * score).mean(2),
        "sim_pop": ((similarity * popularity).sum(2) + 2 * popularity[:, 0])
        / popularity.sum(2),
        "sim_seenpr": (abs(gap) * viewed).sum(2) / (seen.sum(1)[:, None] + 1e-8),
        "pr_sump": (local * score).sum(2) / local.sum(2),
        "pr_sumsem": (local * relevance[:, None, :]).sum(2) / local.sum(2) - relevance,
        "age_close": (abs(age_gap) < 0.01).sum(2),
    }


@threadpool_limits.wrap(limits=4, user_api="blas")
def context_features(group, basic, scores, titles, title_ids):
    first = starts(group)
    counts = np.diff(np.r_[first, len(group)])
    result = {}

    def mean(x):
        return (np.add.reduceat(x, first) / counts)[group]

    def maximum(x):
        return np.maximum.reduceat(x, first)[group]

    def get(name):
        return basic[name].to_numpy().astype(float)

    def relative(name, x):
        avg = mean(x)
        delta = x - avg
        std = np.sqrt(mean(delta**2))
        frame = pl.DataFrame({"group": group, "score": x})
        rank = frame.select(pl.col("score").rank(descending=True).over("group"))
        ranks = rank.to_series().to_numpy()
        result[name] = x
        result[name + "_d"] = delta
        result[name + "_m"] = avg
        result[name + "_b"] = x - maximum(x)
        result[name + "_z"] = delta / (std + 1e-5)
        result[name + "_s"] = std
        result[name + "_r"] = ranks
        result[name + "_pct"] = (ranks - 0.5) / counts[group]

    for column in scores:
        relative(column.name, column.to_numpy().astype(float))
    sem = (
        6 * result["e5"]
        + get("lstm_cos")
        + 0.7 * get("lat_cos")
        + 0.07 * result["mm"]
        + 0.5 * get("lstm_q")
    )
    relative("sem", sem)
    pctr = get("p_z")
    price = get("pr_rel")
    age = get("age_delta")
    views = np.nan_to_num(get("user_item_views_7d"))
    seen = views > 0
    gap = get("ua")
    distance = np.nan_to_num(gap, nan=15.0)
    median = get("u_med")
    result["seen_d"] = seen - mean(seen.astype(float))
    result["user_price_closer"] = np.nan_to_num(abs(median) - gap)
    result["user_rel_signed"] = np.sign(np.nan_to_num(median)) * price
    result["user_mismatch"] = abs(median)
    result["u2_bestdist"] = -maximum(-distance)
    result["u2_second"] = -maximum(np.where(get("u2_rank") > 1, -distance, -15))
    result["top_txy"] = mean(pctr * result["sem_d"])
    result["top_pr"] = mean(pctr * price)
    result["top_age"] = mean(pctr * age)
    result["prtext"] = mean(result["sem_d"] * price)

    for name, logits in (
        ("semw", sem * 3),
        ("joint", sem * 2 + np.clip(pctr, -3, 3)),
        ("hist", -distance * 3),
        ("hi", np.log(0.2 + views * 15)),
    ):
        weight = np.exp(logits - maximum(logits))
        mass = mean(weight)
        delta = price - mean(weight * price) / mass
        result[name + "_pr"] = delta
        result[name + "_prabs"] = abs(delta)
        result[name + "_spread"] = np.sqrt(mean(weight * delta**2) / mass)
        result[name + "_txt"] = sem - mean(weight * sem) / mass

    for size in np.unique(counts):
        groups = np.flatnonzero(counts == size)
        for i in range(0, len(groups), 800):
            batch = groups[i : i + 800]
            ix = first[batch, None] + np.arange(size)
            vectors = titles[title_ids[ix]].astype(np.float32)
            values = neighbors(vectors, price[ix], age[ix], pctr[ix], seen[ix], sem[ix])
            for name, value in values.items():
                if name not in result:
                    result[name] = np.empty(len(group), dtype=np.float32)
                result[name][ix] = value
    return pl.DataFrame(
        {name: x.astype(np.float32, copy=False) for name, x in result.items()}
    )
