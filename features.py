"""User-level behavioral feature extraction (four semantic views)."""
import numpy as np
import pandas as pd

VIEWS = {
    "volume":   ["n_events", "events_per_day", "max_per_hour"],
    "network":  ["n_ips", "ips_per_event"],
    "temporal": ["night_share", "hour_entropy", "hour_kl"],
    "action":   ["n_actions", "top_action_share", "admin_share", "fail_rate"],
}

def build_features(log, admin_actions):
    log = log.copy()
    log["hour"] = log["timestamp"].dt.hour
    g = log.groupby("user_id")
    span = max(1, (log["timestamp"].max() - log["timestamp"].min()).days + 1)
    pop_p = np.bincount(log["hour"], minlength=24) / len(log)

    f = pd.DataFrame(index=g.size().index)
    f["n_events"] = g.size()
    f["events_per_day"] = f["n_events"] / span
    f["n_ips"] = g["ip"].nunique()
    f["n_actions"] = g["action"].nunique()
    f["night_share"] = g["hour"].apply(lambda h: ((h >= 2) & (h < 6)).mean())
    f["fail_rate"] = 1 - g["success"].mean()
    log["hb"] = log["timestamp"].dt.floor("h")
    f["max_per_hour"] = log.groupby(["user_id", "hb"]).size().groupby("user_id").max()

    def hent(h):
        p = np.bincount(h, minlength=24) / len(h); p = p[p > 0]
        return -(p * np.log(p)).sum()
    f["hour_entropy"] = g["hour"].apply(hent)

    def hkl(h):
        n = len(h)
        p = (np.bincount(h, minlength=24) + 0.5) / (n + 12)
        q = (pop_p * n + 0.5) / (n + 12)
        return float((p * np.log(p / q)).sum())
    f["hour_kl"] = g["hour"].apply(hkl)

    f["top_action_share"] = g["action"].apply(
        lambda a: a.value_counts(normalize=True).iloc[0])
    adm = set(admin_actions)
    f["admin_share"] = g["action"].apply(lambda a: a.isin(adm).mean())
    f["ips_per_event"] = f["n_ips"] / f["n_events"]
    return f.fillna(0)
