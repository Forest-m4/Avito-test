import polars as pl

FIELDS = ["day", "item_id", "query", "title", "category", "price"]
GROUPS = {
    "it": ["item_id"],
    "iq": ["item_id", "query"],
    "tit": ["title", "category"],
    "qq": ["query", "category"],
}


def prepare_history(rows, actions=False):
    pctr = pl.col("pctr")
    fields = FIELDS + ["target"] if actions else FIELDS
    return rows.select(
        *fields,
        (pctr - pctr.mean().over("search_id")).alias("delta"),
        pctr.rank(descending=True).over("search_id").alias("rank"),
    )


def daily_features(rows, history):
    day = rows["day"].min()
    past = history.filter(pl.col("day") < day)
    actions = "target" in past.columns
    if actions:
        past = past.with_columns(
            pl.when(pl.col("day") < day - 1).then(pl.col("target")).alias("target")
        )
    target = pl.col("target")
    for name, keys in GROUPS.items():
        stats = []
        if name == "it":
            stats.extend(
                [
                    pl.col("query").n_unique().alias("queries"),
                    pl.col("day").n_unique().alias("ndays"),
                ]
            )
        count = name + "_n"
        price = name + "_price"
        stats.append(pl.len().alias(count))
        if actions:
            stats.extend(
                [
                    target.sum().alias(name + "_y"),
                    ((target.sum() + 0.1) / (target.count() + 5)).alias(name + "_rate"),
                ]
            )
        stats.append(pl.col("price").median().alias(price))
        if name != "qq":
            stats.extend(
                [
                    pl.col("delta").mean().alias(name + "_dp"),
                    pl.col("rank").mean().alias(name + "_r"),
                ]
            )
        if actions and name in ("tit", "qq"):
            stats.append(
                pl.col("price").filter(target > 0).median().alias("click_price")
            )
        summary = past.group_by(keys).agg(stats)
        rows = rows.join(summary, on=keys, how="left", maintain_order="left")
        rows = rows.with_columns(
            pl.col(count).fill_null(0),
            ((pl.col("price") + 1) / (pl.col(price) + 1)).alias(price),
        )
        if actions:
            rows = rows.with_columns(
                pl.col(name + "_y").fill_null(0),
                pl.col(name + "_rate").fill_null(0.02),
            )
        if "click_price" in rows.columns:
            diff = ((pl.col("price") + 1) / (pl.col("click_price") + 1)).log()
            rows = rows.with_columns(
                diff.alias(name + "_click"), diff.abs().alias(name + "_abs")
            ).drop("click_price")
    return rows.drop(FIELDS)


def history_features(rows, history):
    keys = rows.select(FIELDS).with_row_index()
    if keys["day"].min() > history["day"].max() + 1:
        parts = [keys]
    else:
        parts = keys.partition_by("day")
    result = pl.concat([daily_features(part, history) for part in parts])
    return result.sort("index").drop("index").cast(pl.Float32)


def add_history(rows, history):
    return rows.hstack(history_features(rows, history))
