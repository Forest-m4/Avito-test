import numpy as np
import polars as pl

from metrics import starts
from text_features import text_features


def features(rows):
    group = rows["search_id"].rle_id().to_numpy()
    first = starts(group)
    counts = np.diff(np.r_[first, len(rows)])
    size = counts[group]

    def mean(x):
        return (np.add.reduceat(x, first) / counts)[group]

    def maximum(x):
        return np.maximum.reduceat(x, first)[group]

    def minimum(x):
        return np.minimum.reduceat(x, first)[group]

    def median(x):
        return (
            pl.DataFrame({"g": group, "x": x})
            .select(pl.col("x").median().over("g"))
            .to_series()
            .to_numpy()
        )

    cols = {"size": size, "regime": rows["day"].to_numpy() >= 3}
    raw = rows.drop(
        "search_id", "item_id", "day", "target", "query", "title", strict=False
    )
    for col in raw.cast(pl.Float32):
        cols[col.name] = col.to_numpy()
    cols.update(text_features(rows))

    def rank(name, x):
        frame = pl.DataFrame({"g": group, "x": x})
        ranks = (
            frame.select(pl.col("x").rank("average", descending=True).over("g"))
            .to_series()
            .to_numpy()
        )
        cols[name + "_rank"] = ranks
        cols[name + "_pct"] = (ranks - 0.5) / size

    def relative(name, x):
        rank(name, x)
        avg = mean(x)
        delta = x - avg
        std = np.sqrt(mean(delta**2))
        cols[name + "_mean"] = avg
        cols[name + "_delta"] = delta
        cols[name + "_std"] = std
        cols[name + "_z"] = delta / (std + 1e-5)

    p = cols["pctr"].astype(float)
    relative("p", p)
    high, low = maximum(p), minimum(p)
    cols["p_max"] = high
    cols["p_min"] = low
    cols["p_best"] = high - p
    cols["p_rel"] = p / (cols["p_mean"] + 1e-5)
    cols["p_brel"] = p / (high + 1e-5)
    cols["p_norm"] = (p - low) / (high - low + 1e-5)
    cols["p_med_delta"] = p - median(p)
    cols["p_stdn"] = cols["p_std"] / (cols["p_mean"] + 0.01)
    cols["p_gap"] = high - maximum(np.where(p == high, 0, p))

    age = cols["item_age_days"]
    log_age = np.log(np.maximum(age, 1e-5))
    relative("age", log_age)
    cols["age_best"] = maximum(log_age) - log_age
    cols["freshness"] = log_age - minimum(log_age)
    cols["young"] = mean((age < 3).astype(float))

    price = cols["price"]
    log_price = np.log(np.maximum(1, price).astype(float))
    relative("pr", log_price)
    cols["pr_max"] = maximum(log_price)
    cols["pr_min"] = minimum(log_price)
    cols["pr_minrel"] = log_price - cols["pr_min"]
    cols["pr_maxrel"] = log_price - cols["pr_max"]
    cols["pr_med"] = median(log_price)
    cols["pr_rel"] = log_price - cols["pr_med"]
    cols["pr_abs"] = abs(cols["pr_rel"])
    rank("pr_abs", cols["pr_abs"])
    cols["price_last2"] = price % 100
    cols["price_last3"] = price % 1000
    scale = np.floor(log_price / np.log(10)) * np.log(10)
    cols["price_sig"] = np.round(np.exp(log_price - scale), 3)
    steps = [5, 10, 50, 100, 500, 1000, 5000, 10000, 50000]
    cols["round"] = sum((price % step == 0).astype(float) for step in steps)

    views = cols["user_item_views_7d"]
    category_views = cols["user_logcat_views_7d"]
    cols["prev"] = maximum(views)
    cols["sumseen"] = mean(views) * size
    cols["manyseen"] = mean((views > 0).astype(float)) * size
    cols["latest"] = (
        cols["user_item_hours_since_view"] - cols["user_logcat_hours_since_view"]
    )
    cols["viewfrac"] = views / (category_views + 0.01)
    cols["lc_delta"] = category_views - maximum(category_views)
    cols["lc_fraction"] = category_views / (maximum(category_views) + 0.01)
    cols["ua"] = abs(cols["price_vs_user_logcat_median_7d"])
    cols["u_med"] = (
        cols["pr_med"] - np.log(cols["user_logcat_median_view_price_7d"])
    ).astype(np.float32)
    cols["urel"] = cols["ua"] - abs(cols["u_med"])
    closeness = -np.nan_to_num(cols["ua"], nan=15.0)
    rank("u2", closeness)
    cols["u2_delta"] = closeness - mean(closeness)
    cols["u2_best"] = maximum(closeness) - closeness
    reference = cols["pr_med"] - 0.5 * np.nan_to_num(cols["u_med"])
    cols["pr_blend"] = abs(log_price - reference)

    groups = ["search_id", "price"]
    repeated = rows.select(
        pl.len().over(groups).alias("price_same"),
        pl.col("pctr").rank(descending=True).over(groups).alias("price_bestp"),
        pl.col("item_age_days").rank().over(groups).alias("price_newest"),
        pl.len()
        .over("search_id", "user_logcat_views_7d")
        .alias("user_logcat_views_7d_same"),
    )
    for col in repeated:
        cols[col.name] = col.to_numpy()

    weights = np.exp(np.clip(cols["p_z"].astype(np.float32), -4, 6))
    cols["p_z_wp"] = log_price - mean(weights * log_price) / mean(weights)
    cols["p_z_abswp"] = abs(cols["p_z_wp"])
    return pl.DataFrame(
        {name: values.astype(np.float32, copy=False) for name, values in cols.items()}
    )
