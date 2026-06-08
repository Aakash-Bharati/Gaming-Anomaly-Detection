"""
Synthetic data generator for the Gaming Income Anomaly Detection System.

Simulates three user populations:
  - Normal gamers    : balanced, skill-based, low volatility
  - Addiction risk   : loss-chasing, late-night, deposit spikes, declining ratio
  - Compliance risk  : income fragmentation, smurfing patterns, P2P abuse

Each user gets 90 days of simulated transaction history compressed into
a single row of engineered features — matching the structure of real datasets
like the Kaggle Gaming Behavior dataset and the ScienceDirect casino transactions.
"""

import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import SYNTHETIC_CONFIG, FEATURE_COLUMNS, LABEL_COLUMN, RISK_LABELS

RNG = np.random.default_rng(SYNTHETIC_CONFIG["random_seed"])


# ─── Helper samplers ──────────────────────────────────────────────────────────

def _clamp(arr, lo, hi):
    return np.clip(arr, lo, hi)

def _pos(arr):
    return np.abs(arr)


# ─── Population generators ────────────────────────────────────────────────────

def generate_normal_users(n: int) -> pd.DataFrame:
    """
    Legitimate gamers: stable sessions, moderate income, balanced hours.
    Win/loss ratio clusters around 1.0 (skill-based, no tilt).
    """
    records = []
    for _ in range(n):
        session_mean = RNG.normal(45, 15)           # avg 45 min sessions
        session_std  = RNG.uniform(5, 20)
        s7  = int(RNG.normal(8, 3))
        s30 = int(RNG.normal(28, 8))
        wl_ratio   = RNG.normal(1.02, 0.18)         # slight skill edge
        wl_vol     = RNG.uniform(0.05, 0.2)
        dep_count  = int(RNG.normal(4, 2))
        dep_mean   = RNG.normal(800, 300)
        dep_std    = RNG.normal(150, 80)
        dep_spike  = RNG.uniform(0, 0.5)            # no significant spike
        wd_count   = int(RNG.normal(3, 1))
        wd_dep_r   = RNG.uniform(0.6, 1.2)          # mostly withdrawing what they deposit
        net_income = RNG.normal(500, 400)
        inc_vol    = RNG.uniform(100, 600)
        p2p_count  = int(RNG.uniform(0, 8))
        p2p_val    = RNG.uniform(0, 2000)
        tod_bias   = RNG.uniform(0.0, 0.35)         # mostly daytime/evening
        acc_age    = int(RNG.uniform(90, 1800))
        games      = int(RNG.uniform(2, 15))
        purchases  = RNG.uniform(0, 1500)

        records.append([
            _clamp(session_mean, 5, 300),
            _pos(session_std),
            max(0, s7), max(0, s30),
            _clamp(wl_ratio, 0.1, 5),
            _pos(wl_vol),
            max(0, dep_count), _pos(dep_mean), _pos(dep_std),
            _clamp(dep_spike, 0, 1),
            max(0, wd_count),
            _clamp(wd_dep_r, 0, 5),
            net_income, _pos(inc_vol),
            max(0, p2p_count), _pos(p2p_val),
            _clamp(tod_bias, 0, 1),
            max(30, acc_age), max(1, games),
            _pos(purchases),
            0,   # label: Normal
        ])
    return pd.DataFrame(records, columns=FEATURE_COLUMNS + [LABEL_COLUMN])


def generate_addiction_users(n: int) -> pd.DataFrame:
    """
    Behavioral anomalies: loss-chasing pattern.
    Signature: win/loss declining, deposit spikes, late-night bias,
    high session volatility, withdrawal << deposit (chasing losses).
    """
    records = []
    for _ in range(n):
        session_mean = RNG.normal(120, 40)          # long sessions (4–5 hrs typical)
        session_std  = RNG.uniform(30, 90)          # highly variable — binge/crash
        s7  = int(RNG.normal(18, 5))               # almost daily
        s30 = int(RNG.normal(55, 10))
        wl_ratio   = RNG.normal(0.6, 0.25)         # losing more than winning
        wl_vol     = RNG.uniform(0.3, 0.8)         # wildly unstable ratio
        dep_count  = int(RNG.normal(14, 5))        # frequent top-ups
        dep_mean   = RNG.normal(2500, 1000)        # large, desperate deposits
        dep_std    = RNG.normal(800, 300)           # highly variable amounts
        dep_spike  = RNG.uniform(0.6, 1.0)         # clear spike signature
        wd_count   = int(RNG.normal(2, 1))         # rarely withdrawing
        wd_dep_r   = RNG.uniform(0.05, 0.3)        # withdrawing <30% of deposits
        net_income = RNG.normal(-3000, 2000)       # net loss
        inc_vol    = RNG.uniform(1500, 5000)       # extreme income volatility
        p2p_count  = int(RNG.uniform(0, 5))        # low p2p (addiction, not fraud)
        p2p_val    = RNG.uniform(0, 500)
        tod_bias   = RNG.uniform(0.55, 0.95)       # heavy late-night play
        acc_age    = int(RNG.uniform(30, 500))     # often newer or recycled accounts
        games      = int(RNG.uniform(1, 4))        # fixated on 1–2 games
        purchases  = RNG.uniform(500, 8000)        # high in-game spending

        records.append([
            _clamp(session_mean, 5, 600),
            _pos(session_std),
            max(0, s7), max(0, s30),
            _clamp(wl_ratio, 0.05, 3),
            _pos(wl_vol),
            max(0, dep_count), _pos(dep_mean), _pos(dep_std),
            _clamp(dep_spike, 0, 1),
            max(0, wd_count),
            _clamp(wd_dep_r, 0, 5),
            net_income, _pos(inc_vol),
            max(0, p2p_count), _pos(p2p_val),
            _clamp(tod_bias, 0, 1),
            max(30, acc_age), max(1, games),
            _pos(purchases),
            1,   # label: Behavioral Risk
        ])
    return pd.DataFrame(records, columns=FEATURE_COLUMNS + [LABEL_COLUMN])


def generate_compliance_users(n: int) -> pd.DataFrame:
    """
    Compliance anomalies: tax evasion / smurfing pattern.
    Signature: high gross income, fragmented into sub-threshold withdrawals,
    high P2P trades (asset laundering), many unique games (account cycling).
    """
    records = []
    for _ in range(n):
        session_mean = RNG.normal(35, 12)           # controlled, professional play
        session_std  = RNG.uniform(3, 15)           # consistent (skilled, not tilting)
        s7  = int(RNG.normal(10, 3))
        s30 = int(RNG.normal(35, 8))
        wl_ratio   = RNG.normal(1.8, 0.4)          # strong win rate (pro / botted)
        wl_vol     = RNG.uniform(0.05, 0.15)       # stable — skill-based wins
        dep_count  = int(RNG.normal(6, 2))
        dep_mean   = RNG.normal(500, 200)           # modest deposits (cover)
        dep_std    = RNG.normal(80, 40)
        dep_spike  = RNG.uniform(0.0, 0.3)         # no spike (deliberate)
        wd_count   = int(RNG.normal(20, 5))        # MANY small withdrawals = smurfing
        wd_dep_r   = RNG.uniform(3.0, 8.0)         # withdrawing much more than deposited
        net_income = RNG.normal(15000, 5000)       # high net income
        inc_vol    = RNG.uniform(200, 800)          # low volatility (calculated)
        p2p_count  = int(RNG.uniform(20, 80))      # heavy P2P (value extraction)
        p2p_val    = RNG.uniform(5000, 40000)      # high value P2P
        tod_bias   = RNG.uniform(0.1, 0.4)         # normal hours (professional)
        acc_age    = int(RNG.uniform(14, 120))     # newer accounts (fresh smurfs)
        games      = int(RNG.uniform(8, 25))       # many games (multi-account cycling)
        purchases  = RNG.uniform(0, 300)            # minimal in-game spend (ROI focus)

        records.append([
            _clamp(session_mean, 5, 300),
            _pos(session_std),
            max(0, s7), max(0, s30),
            _clamp(wl_ratio, 0.1, 10),
            _pos(wl_vol),
            max(0, dep_count), _pos(dep_mean), _pos(dep_std),
            _clamp(dep_spike, 0, 1),
            max(0, wd_count),
            _clamp(wd_dep_r, 0, 10),
            net_income, _pos(inc_vol),
            max(0, p2p_count), _pos(p2p_val),
            _clamp(tod_bias, 0, 1),
            max(14, acc_age), max(1, games),
            _pos(purchases),
            2,   # label: Compliance Risk
        ])
    return pd.DataFrame(records, columns=FEATURE_COLUMNS + [LABEL_COLUMN])


# ─── Main generation function ─────────────────────────────────────────────────

def generate_dataset(save: bool = True) -> pd.DataFrame:
    cfg = SYNTHETIC_CONFIG
    print(f"Generating synthetic dataset...")
    print(f"  Normal users    : {cfg['n_normal_users']}")
    print(f"  Addiction users : {cfg['n_addiction_users']}")
    print(f"  Compliance users: {cfg['n_compliance_users']}")

    df_normal     = generate_normal_users(cfg["n_normal_users"])
    df_addiction  = generate_addiction_users(cfg["n_addiction_users"])
    df_compliance = generate_compliance_users(cfg["n_compliance_users"])

    df = pd.concat([df_normal, df_addiction, df_compliance], ignore_index=True)

    # Add user IDs
    df.insert(0, "user_id", [f"USR_{i:05d}" for i in range(len(df))])

    # Shuffle
    df = df.sample(frac=1, random_state=cfg["random_seed"]).reset_index(drop=True)

    print(f"\nDataset shape: {df.shape}")
    print(f"Label distribution:\n{df[LABEL_COLUMN].value_counts().rename(RISK_LABELS)}")

    if save:
        out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                           "data", "synthetic", "gaming_synthetic.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\nSaved to: {out}")

    return df


if __name__ == "__main__":
    df = generate_dataset(save=True)
    print("\nSample rows:")
    print(df.head(3).to_string())
