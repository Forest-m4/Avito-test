import numpy as np
import torch

from metrics import Eval

FEATURES = """
regime size user_known user_history_present user_logcat_view_share_7d
user_views_7d user_logcat_views_7d user_logcat_hours_since_view user_item_views_7d
user_item_hours_since_view user_logcat_median_view_price_7d price_vs_user_logcat_median_7d
ua u_med urel u2_pct u2_delta u2_best prev manyseen latest viewfrac lc_delta lc_fraction
user_logcat_views_7d_same
pctr p_rank p_pct p_mean p_delta p_std p_z p_min p_max p_best p_rel p_brel p_med_delta
p_stdn p_gap p_norm item_age_days age_pct age_delta age_std age_z age_mean freshness young
price pr_pct pr_delta pr_std pr_mean pr_z pr_minrel pr_maxrel pr_med pr_rel pr_abs
pr_abs_pct price_last2 price_last3 price_sig round pr_blend price_same title_same
tlen nt nu nq qlen qnums tnums numextra nummiss numhit miss hit extra exact prefix
t_in_q trans_in first4 first_in last_in titlefirst lenratio edit ledit part sort set
start word_q word_t stem_q stem_t tri_cos lat_cos bi_cos lstm_q lstm_t lstm_cos
digits latins hidden new orig used repair slash comma brackets dash
tlen_delta tlen_mean tlen_pct nt_delta stem_q_pct stem_q_delta stem_q_best stem_q_mean
lat_cos_pct lat_cos_delta lat_cos_mean lat_cos_best edit_pct edit_delta numhit_delta
word_q_delta lstm_cos_delta lstm_cos_best p_z_wp p_z_abswp match_wp match_abswp
mm mm_pct mm_d mm_m mm_b mm_s mm_z e5 e5_pct e5_d e5_m e5_b e5_s e5_z
cent cent_pct cent_d cent_m cent_s cent_z sem sem_pct sem_d sem_m sem_b sem_s sem_z
seen_d user_price_closer user_rel_signed user_mismatch u2_bestdist top_txy top_pr
top_age prtext semw_pr semw_prabs semw_spread joint_pr joint_prabs joint_spread
hist_txt hist_pr hist_prabs hi_pr hi_prabs hi_txt sim_max sim_seen sim_w sim_price
sim_near density dense_below dense_above pct_price nlsim substitute diffsim diffabs
simp sim_age sim_cent sim_pop sim_seenpr pr_sump pr_sumsem
it_n it_y it_r it_dp iq_n iq_y tit_n tit_y tit_dp qq_n qq_price qq_click qq_abs
"""

LOG_FEATURES = """
price item_age_days user_views_7d user_item_views_7d user_logcat_views_7d
user_logcat_hours_since_view user_item_hours_since_view user_logcat_median_view_price_7d
sim_w it_n iq_n tit_n qq_n price_same title_same p_rank manyseen prev tnums tlen nt nq
qlen qq_price nlsim substitute pct_price lc_delta viewfrac p_rel p_stdn latest pr_abs
"""


def numeric_features(frame):
    columns = []
    log_columns = set(LOG_FEATURES.split())
    for name in FEATURES.split():
        values = frame[name].to_numpy()
        if name == "p_rank":
            columns.append(values == 1)
        elif name == "ua":
            columns.extend([np.minimum(values, 0.3), np.isfinite(values)])
        elif name == "pr_rel":
            columns.append(values.clip(-0.4, 0.4))
        elif name == "user_item_views_7d":
            columns.extend([values > 0, values > 1])
        elif name == "u2_pct":
            columns.append(frame["u2_rank"].to_numpy() == 1)
        elif name == "latest":
            columns.append(values == 0)
        if name in log_columns:
            values = np.sign(values) * np.log1p(abs(values))
        columns.append(values)
    return np.stack(columns, dtype=np.float32).T


def normalize(train, other):
    for a, b in zip(train.T, other.T, strict=True):
        values = a.astype(float)
        values[~np.isfinite(values)] = np.nan
        std = np.nanstd(values) if np.isfinite(values).any() else 0
        if std < 1e-4:
            a.fill(0)
            b.fill(0)
            continue
        mean = np.nanmean(values)
        for column in (a, b):
            column[:] = np.nan_to_num((column - mean) / std).clip(-5, 5)


class Searches:
    def __init__(self, rows, values, device):
        if len(rows) != len(values):
            raise ValueError("Разное число показов и строк признаков")
        self.x = torch.as_tensor(values, device=device)
        category = rows["category"].to_numpy().astype(np.int64)
        self.category = torch.as_tensor(category, device=device)
        self.recent = rows["day"].to_numpy() >= 3
        group = rows["search_id"].rle_id().to_numpy()
        target = rows["target"].to_numpy() if "target" in rows else np.zeros(len(rows))
        self.groups = Eval(group, target)

    def weights(self, scale):
        g = self.groups
        if not g.ok.all():
            raise ValueError("Для обучения нужны выдачи с действиями")
        weights = g.y / g.idcg[g.g] * np.where(self.recent, scale, 1.0)
        return torch.as_tensor(weights, device=self.x.device, dtype=torch.float32)

    def batches(self, size, rng=None):
        g = self.groups
        order = np.arange(len(g.n))
        if rng is not None:
            rng.shuffle(order)
        order = order[np.argsort(g.n[order], kind="stable")]
        batches = []
        for i in range(0, len(order), size):
            ids = order[i : i + size]
            offset = np.arange(g.n[ids].max())
            mask = offset < g.n[ids, None]
            index = np.where(mask, g.st[ids, None] + offset, 0)
            batches.append(
                (
                    torch.as_tensor(index, device=self.x.device),
                    torch.as_tensor(mask, device=self.x.device),
                )
            )
        if rng is not None:
            rng.shuffle(batches)
        return batches


def prepare(train, train_x, other, other_x, device):
    a = numeric_features(train_x)
    b = numeric_features(other_x)
    normalize(a, b)
    return Searches(train, a, device), Searches(other, b, device)
