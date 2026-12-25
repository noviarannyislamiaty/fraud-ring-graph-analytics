"""Synthetic data generator for the Paloma Pay (fictional) wallet.

Produces three tables:

* ``accounts``    - one row per wallet account, with ground truth (``is_fraud``,
  ``ring_id``, ``ring_type``) that is used ONLY for evaluation.
* ``identifiers`` - (account_id, id_type, value) links: device ID, phone, address,
  IP and card fingerprint.
* ``transfers``   - wallet-to-wallet money transfers (src, dst, amount, ts).

Legitimate behaviour deliberately contains confounders (households sharing an
address/device, public IP hubs, small flat-share groups that pay each other,
friends paying each other back) so the problem is not trivially separable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import GeneratorConfig, RING_TYPES

BASE_TS = pd.Timestamp("2026-06-01")


@dataclass
class Dataset:
    accounts: pd.DataFrame
    identifiers: pd.DataFrame
    transfers: pd.DataFrame

    def save(self, folder) -> None:
        from pathlib import Path

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.accounts.to_csv(folder / "accounts.csv", index=False)
        self.identifiers.to_csv(folder / "identifiers.csv", index=False)
        self.transfers.to_csv(folder / "transfers.csv", index=False)

    @classmethod
    def load(cls, folder) -> "Dataset":
        from pathlib import Path

        folder = Path(folder)
        acc = pd.read_csv(folder / "accounts.csv", parse_dates=["signup_ts"], keep_default_na=False)
        acc["is_fraud"] = acc["is_fraud"].astype(int)
        ids = pd.read_csv(folder / "identifiers.csv", keep_default_na=False)
        tx = pd.read_csv(folder / "transfers.csv", parse_dates=["ts"])
        return cls(acc, ids, tx)


class _Builder:
    def __init__(self, cfg: GeneratorConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.accounts: list[dict] = []
        self.ids: list[tuple] = []
        self.tx: list[tuple] = []
        self._counter = {"device": 0, "phone": 0, "address": 0, "ip": 0, "card": 0}

    # ---------------------------------------------------------------- helpers
    def new_value(self, kind: str) -> str:
        self._counter[kind] += 1
        n = self._counter[kind]
        # mix with a hash-like suffix so values look like opaque tokens
        token = (n * 2654435761 + self.cfg.seed) % 16**6
        return f"{kind[:3]}_{n:05d}{token:06x}"

    def add_account(self, signup_day: float, is_fraud=0, ring_id="", ring_type="") -> str:
        aid = f"A{len(self.accounts) + 1:05d}"
        self.accounts.append(
            {
                "account_id": aid,
                "signup_ts": BASE_TS + pd.Timedelta(days=float(signup_day)),
                "is_fraud": int(is_fraud),
                "ring_id": ring_id,
                "ring_type": ring_type,
            }
        )
        return aid

    def link(self, aid: str, kind: str, value: str) -> None:
        self.ids.append((aid, kind, value))

    def transfer(self, src: str, dst: str, amount: float, day: float) -> None:
        if src == dst:
            return
        self.tx.append((src, dst, round(float(max(amount, 1.0)), 2), BASE_TS + pd.Timedelta(days=float(day))))

    def amount(self, mu=3.4, sigma=0.8) -> float:
        return float(self.rng.lognormal(mu, sigma))

    # ------------------------------------------------------------ legit users
    def build_legit(self) -> list[str]:
        cfg, rng = self.cfg, self.rng
        legit: list[str] = []
        signup_days = rng.uniform(-365, cfg.days - 10, size=cfg.n_legit)
        for d in signup_days:
            legit.append(self.add_account(d))
        signup = {a["account_id"]: (a["signup_ts"] - BASE_TS).total_seconds() / 86400 for a in self.accounts}
        self.legit_signup = signup

        # households
        order = rng.permutation(legit)
        n_house_members = int(cfg.household_frac * len(legit))
        households: list[list[str]] = []
        i = 0
        while i < n_house_members:
            size = int(rng.integers(2, 5))
            households.append(list(order[i : i + size]))
            i += size
        singles = list(order[n_house_members:])
        self.group_of: dict[str, list[str]] = {}
        for hh in households:
            addr, home_ip = self.new_value("address"), self.new_value("ip")
            shared_dev = self.new_value("device") if rng.random() < 0.5 else None
            for a in hh:
                self.group_of[a] = hh
                self.link(a, "address", addr)
                self.link(a, "ip", home_ip)
                self.link(a, "device", self.new_value("device"))
                if shared_dev and rng.random() < 0.7:
                    self.link(a, "device", shared_dev)
        for a in singles:
            self.link(a, "address", self.new_value("address"))
            self.link(a, "ip", self.new_value("ip"))
            self.link(a, "device", self.new_value("device"))
        for a in legit:
            self.link(a, "phone", self.new_value("phone"))
            self.link(a, "card", self.new_value("card"))
            if rng.random() < 0.1:
                self.link(a, "card", self.new_value("card"))
            if rng.random() < 0.15:  # new phone -> second device
                self.link(a, "device", self.new_value("device"))

        # public IP hubs (cafes, campus NAT): many unrelated users -> pruned later
        n_hubs = cfg.shared_ip_hubs if cfg.shared_ip_hubs is not None else max(3, cfg.n_legit // 120)
        hubs = [self.new_value("ip") for _ in range(n_hubs)]
        for a in legit:
            if rng.random() < 0.4:
                self.link(a, "ip", hubs[int(rng.integers(len(hubs)))])

        # benign tight groups (flat-shares / small offices) - strongest confounder
        pool = rng.permutation(singles)
        p = 0
        for _ in range(cfg.legit_tight_groups):
            size = int(rng.integers(3, 6))
            grp = list(pool[p : p + size])
            p += size
            if len(grp) < 3:
                break
            ip = self.new_value("ip")
            for a in grp:
                self.link(a, "ip", ip)
                self.group_of[a] = grp
            # they split rent / bills: some round-robin payments
            for _ in range(int(rng.integers(2, 6))):
                day = rng.uniform(0, cfg.days)
                for k in range(len(grp)):
                    if rng.random() < 0.6:
                        self.transfer(grp[k], grp[(k + 1) % len(grp)], self.amount(4.0, 0.4), day + rng.uniform(0, 5))

        # everyday P2P transfers with preferential attachment to popular accounts
        self.spend_mu = {a: float(rng.normal(3.4, 0.7)) for a in legit}
        popularity = rng.zipf(1.8, size=len(legit)).astype(float)
        popularity = np.minimum(popularity, 200)
        probs = popularity / popularity.sum()
        legit_arr = np.array(legit)
        for a in legit:
            n_out = rng.poisson(cfg.legit_tx_mean)
            start = max(0.0, signup[a])
            for _ in range(n_out):
                if a in self.group_of and rng.random() < 0.3:
                    dst = self.group_of[a][int(rng.integers(len(self.group_of[a])))]
                else:
                    dst = legit_arr[rng.choice(len(legit), p=probs)]
                self.transfer(a, str(dst), self.amount(self.spend_mu[a], 0.6), rng.uniform(start, cfg.days))

        # friends paying each other back (benign 2-cycles)
        for _ in range(cfg.legit_cycle_pairs):
            x, y = rng.choice(legit_arr, size=2, replace=False)
            day = rng.uniform(0, cfg.days - 5)
            amt = self.amount()
            self.transfer(str(x), str(y), amt, day)
            self.transfer(str(y), str(x), amt * rng.uniform(0.9, 1.1), day + rng.uniform(0.5, 10))
        # resellers / top-up agents: receive and pay out within hours (benign pass-through)
        agents = rng.choice(legit_arr, size=cfg.legit_agents, replace=False)
        for ag in agents:
            for _ in range(int(rng.integers(4, 12))):
                day = rng.uniform(0, cfg.days - 1)
                amt = self.amount(4.8, 0.5)
                self.transfer(str(rng.choice(legit_arr)), str(ag), amt, day)
                self.transfer(str(ag), str(rng.choice(legit_arr)), amt * rng.uniform(0.9, 0.99), day + rng.uniform(0.5, 5) / 24)
        # dormant users who come back for one big purchase / rent (benign bust-out look-alike)
        for a in rng.choice(legit_arr, size=cfg.legit_dormant_bursts, replace=False):
            day = rng.uniform(cfg.days - 30, cfg.days - 2)
            for _ in range(int(rng.integers(1, 4))):
                self.transfer(str(a), str(rng.choice(legit_arr)), self.amount(5.6, 0.4), day + rng.uniform(0, 1.5))
        return legit

    # -------------------------------------------------------------- fraud rings
    def _camouflage(self, members: list[str], legit: list[str], start: float) -> None:
        rng = self.rng
        for m in members:
            for _ in range(rng.poisson(1.0)):
                self.transfer(m, str(rng.choice(legit)), self.amount(), rng.uniform(start, self.cfg.days))

    def ring_synthetic_identity(self, rid: str, legit: list[str]) -> None:
        rng, cfg = self.rng, self.cfg
        size = int(rng.integers(4, 10))
        t0 = rng.uniform(0, cfg.days - 40)
        members = [self.add_account(t0 + rng.uniform(0, 5), 1, rid, "synthetic_identity") for _ in range(size)]
        careful = rng.random() < 0.35  # careful rings rotate more devices
        n_dev = int(rng.integers(1, 3)) if not careful else size // 2 + 1
        devices = [self.new_value("device") for _ in range(n_dev)]
        addrs = [self.new_value("address") for _ in range(int(rng.integers(1, 4)))]
        cards = [self.new_value("card") for _ in range(int(rng.integers(1, 3)))]
        phones = [self.new_value("phone") for _ in range(max(2, size - 2))]
        ring_ip = self.new_value("ip")
        for m in members:
            self.link(m, "device", devices[int(rng.integers(len(devices)))])
            self.link(m, "address", addrs[int(rng.integers(len(addrs)))])
            self.link(m, "phone", phones[int(rng.integers(len(phones)))])
            if rng.random() < 0.7:
                self.link(m, "card", cards[int(rng.integers(len(cards)))])
            else:
                self.link(m, "card", self.new_value("card"))
            if rng.random() < 0.8:
                self.link(m, "ip", ring_ip)
            else:
                self.link(m, "ip", self.new_value("ip"))
        # funds pulled from victims / promos then funnelled to a collector
        collector = members[0]
        for m in members[1:]:
            for _ in range(int(rng.integers(1, 3))):
                day = rng.uniform(t0 + 5, min(cfg.days, t0 + 40))
                self.transfer(str(rng.choice(legit)), m, self.amount(4.2, 0.5), day)
                self.transfer(m, collector, self.amount(4.0, 0.5), day + rng.uniform(0.1, 2))
        self._camouflage(members, legit, t0 + 5)

    def ring_mule_chain(self, rid: str, legit: list[str]) -> None:
        rng, cfg = self.rng, self.cfg
        size = int(rng.integers(4, 9))
        t0 = rng.uniform(0, cfg.days - 50)
        members = [self.add_account(t0 + rng.uniform(0, 20), 1, rid, "mule_chain") for _ in range(size)]
        ips = [self.new_value("ip") for _ in range(2)]
        for m in members:
            self.link(m, "device", self.new_value("device"))
            self.link(m, "phone", self.new_value("phone"))
            self.link(m, "address", self.new_value("address"))
            self.link(m, "card", self.new_value("card"))
            if rng.random() < 0.4:
                self.link(m, "ip", ips[int(rng.integers(2))])
            else:
                self.link(m, "ip", self.new_value("ip"))
        for _ in range(int(rng.integers(3, 7))):
            day = rng.uniform(t0 + 21, cfg.days - 2)
            total = 0.0
            for _v in range(int(rng.integers(2, 5))):
                amt = self.amount(4.4, 0.5)
                total += amt
                self.transfer(str(rng.choice(legit)), members[0], amt, day)
            for k in range(size - 1):
                day += rng.uniform(1, 6) / 24.0  # forwards within hours
                total *= rng.uniform(0.93, 0.98)  # mule keeps a small cut
                self.transfer(members[k], members[k + 1], total, day)
        self._camouflage(members, legit, t0 + 21)

    def ring_circular(self, rid: str, legit: list[str]) -> None:
        rng, cfg = self.rng, self.cfg
        size = int(rng.integers(3, 8))
        t0 = rng.uniform(0, cfg.days - 40)
        members = [self.add_account(t0 + rng.uniform(0, 15), 1, rid, "circular") for _ in range(size)]
        shared_card = self.new_value("card")
        shared_dev = self.new_value("device")
        share_dev = rng.random() < 0.5
        for i, m in enumerate(members):
            self.link(m, "phone", self.new_value("phone"))
            self.link(m, "address", self.new_value("address"))
            self.link(m, "ip", self.new_value("ip"))
            self.link(m, "device", shared_dev if (i < 2 and share_dev) else self.new_value("device"))
            self.link(m, "card", shared_card if rng.random() < 0.35 else self.new_value("card"))
        for _ in range(int(rng.integers(3, 8))):
            day = rng.uniform(t0 + 15, cfg.days - 2)
            amt = self.amount(4.6, 0.5)
            for k in range(size):
                day += rng.uniform(1, 12) / 24.0
                self.transfer(members[k], members[(k + 1) % size], amt * rng.uniform(0.98, 1.0), day)
        self._camouflage(members, legit, t0 + 15)

    def ring_bust_out(self, rid: str, legit: list[str]) -> None:
        rng, cfg = self.rng, self.cfg
        size = int(rng.integers(4, 9))
        t0 = rng.uniform(-90, -40)
        members = [self.add_account(t0 + rng.uniform(0, 10), 1, rid, "bust_out") for _ in range(size)]
        addr = self.new_value("address")
        phones = [self.new_value("phone") for _ in range(2)]
        for m in members:
            self.link(m, "device", self.new_value("device"))
            self.link(m, "card", self.new_value("card"))
            self.link(m, "ip", self.new_value("ip"))
            if rng.random() < 0.6:
                self.link(m, "address", addr)
            else:
                self.link(m, "address", self.new_value("address"))
            if rng.random() < 0.6:
                self.link(m, "phone", phones[int(rng.integers(2))])
            else:
                self.link(m, "phone", self.new_value("phone"))
        # build trust with small, sparse activity early in the window
        for m in members:
            for _ in range(int(rng.integers(1, 3))):
                self.transfer(m, str(rng.choice(legit)), self.amount(2.8, 0.4), rng.uniform(0, 25))
        # dormancy, then a burst of large transfers to a cash-out member
        burst = rng.uniform(cfg.days - 30, cfg.days - 3)
        cashout = members[0]
        for m in members[1:]:
            for _ in range(int(rng.integers(2, 4))):
                self.transfer(m, cashout, self.amount(5.2, 0.4), burst + rng.uniform(0, 2))
            self.transfer(str(rng.choice(legit)), m, self.amount(4.8, 0.4), burst - rng.uniform(0, 1))

    def build(self) -> Dataset:
        legit = self.build_legit()
        makers = {
            "synthetic_identity": self.ring_synthetic_identity,
            "mule_chain": self.ring_mule_chain,
            "circular": self.ring_circular,
            "bust_out": self.ring_bust_out,
        }
        rid_n = 0
        for rtype in RING_TYPES:
            for _ in range(int(self.cfg.n_rings_per_type.get(rtype, 0))):
                rid_n += 1
                makers[rtype](f"R{rid_n:03d}", legit)
        accounts = pd.DataFrame(self.accounts)
        identifiers = pd.DataFrame(self.ids, columns=["account_id", "id_type", "value"]).drop_duplicates()
        tx = pd.DataFrame(self.tx, columns=["src", "dst", "amount", "ts"]).sort_values("ts").reset_index(drop=True)
        tx.insert(0, "tx_id", [f"T{i + 1:06d}" for i in range(len(tx))])
        return Dataset(accounts, identifiers.reset_index(drop=True), tx)


def generate(cfg: GeneratorConfig | None = None) -> Dataset:
    """Generate a deterministic synthetic dataset."""
    return _Builder(cfg or GeneratorConfig()).build()
