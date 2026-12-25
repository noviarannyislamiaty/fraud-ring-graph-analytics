import pandas as pd
import pytest

from fraudring.config import IDENTIFIER_TYPES, RING_TYPES, GeneratorConfig
from fraudring.generate import BASE_TS, Dataset, generate

from conftest import SMALL_RINGS, small_gen_cfg


def test_tables_have_expected_columns(data):
    assert list(data.accounts.columns) == ["account_id", "signup_ts", "is_fraud", "ring_id", "ring_type"]
    assert list(data.identifiers.columns) == ["account_id", "id_type", "value"]
    assert list(data.transfers.columns) == ["tx_id", "src", "dst", "amount", "ts"]


def test_account_ids_unique(data):
    assert data.accounts["account_id"].is_unique


def test_tx_ids_unique(data):
    assert data.transfers["tx_id"].is_unique


def test_legit_count(data, gen_cfg):
    assert (data.accounts["is_fraud"] == 0).sum() == gen_cfg.n_legit


@pytest.mark.parametrize("rtype", RING_TYPES)
def test_ring_count_per_type(data, rtype):
    rings = data.accounts.loc[data.accounts["ring_type"] == rtype, "ring_id"].nunique()
    assert rings == SMALL_RINGS[rtype]


@pytest.mark.parametrize("rtype,lo,hi", [("synthetic_identity", 4, 9), ("mule_chain", 4, 8),
                                         ("circular", 3, 7), ("bust_out", 4, 8)])
def test_ring_sizes_within_bounds(data, rtype, lo, hi):
    sizes = data.accounts[data.accounts["ring_type"] == rtype].groupby("ring_id").size()
    assert sizes.min() >= lo and sizes.max() <= hi


def test_fraud_flag_consistent_with_ring(data):
    acc = data.accounts
    assert ((acc["is_fraud"] == 1) == (acc["ring_id"] != "")).all()
    assert ((acc["ring_id"] == "") == (acc["ring_type"] == "")).all()


def test_identifier_types_valid(data):
    assert set(data.identifiers["id_type"]) <= set(IDENTIFIER_TYPES)


@pytest.mark.parametrize("kind", ["device", "phone", "address", "ip", "card"])
def test_every_account_has_each_identifier(data, kind):
    have = set(data.identifiers.loc[data.identifiers["id_type"] == kind, "account_id"])
    assert have == set(data.accounts["account_id"])


def test_no_self_transfers(data):
    assert (data.transfers["src"] != data.transfers["dst"]).all()


def test_amounts_positive(data):
    assert (data.transfers["amount"] >= 1.0).all()


def test_transfers_sorted_by_time(data):
    assert data.transfers["ts"].is_monotonic_increasing


def test_transfer_endpoints_are_accounts(data):
    ids = set(data.accounts["account_id"])
    assert set(data.transfers["src"]) <= ids and set(data.transfers["dst"]) <= ids


def test_identifiers_no_duplicates(data):
    assert not data.identifiers.duplicated().any()


def test_deterministic_same_seed():
    a, b = generate(small_gen_cfg(3)), generate(small_gen_cfg(3))
    pd.testing.assert_frame_equal(a.accounts, b.accounts)
    pd.testing.assert_frame_equal(a.transfers, b.transfers)
    pd.testing.assert_frame_equal(a.identifiers, b.identifiers)


def test_different_seed_differs():
    a, b = generate(small_gen_cfg(3)), generate(small_gen_cfg(4))
    assert not a.transfers["amount"].head(50).equals(b.transfers["amount"].head(50))


def test_synthetic_identity_rings_share_devices(data):
    acc, ids = data.accounts, data.identifiers
    for rid in acc.loc[acc["ring_type"] == "synthetic_identity", "ring_id"].unique():
        mem = set(acc.loc[acc["ring_id"] == rid, "account_id"])
        dev = ids[(ids["id_type"] == "device") & ids["account_id"].isin(mem)]
        assert dev["value"].nunique() < len(mem)


def test_synthetic_identity_signup_burst(data):
    acc = data.accounts[data.accounts["ring_type"] == "synthetic_identity"]
    spread = acc.groupby("ring_id")["signup_ts"].agg(lambda s: (s.max() - s.min()).days)
    assert (spread <= 5).all()


def test_circular_rings_contain_full_cycle(data):
    acc, tx = data.accounts, data.transfers
    edges = set(zip(tx["src"], tx["dst"]))
    for rid in acc.loc[acc["ring_type"] == "circular", "ring_id"].unique():
        mem = list(acc.loc[acc["ring_id"] == rid, "account_id"])
        for i in range(len(mem)):
            assert (mem[i], mem[(i + 1) % len(mem)]) in edges


def test_mule_chain_links_consecutive_members(data):
    acc, tx = data.accounts, data.transfers
    edges = set(zip(tx["src"], tx["dst"]))
    for rid in acc.loc[acc["ring_type"] == "mule_chain", "ring_id"].unique():
        mem = list(acc.loc[acc["ring_id"] == rid, "account_id"])
        assert all((mem[i], mem[i + 1]) in edges for i in range(len(mem) - 1))


def test_bust_out_accounts_opened_before_window(data):
    acc = data.accounts[data.accounts["ring_type"] == "bust_out"]
    assert (acc["signup_ts"] < BASE_TS).all()


def test_public_ip_hubs_exist(data):
    counts = data.identifiers[data.identifiers["id_type"] == "ip"].groupby("value")["account_id"].nunique()
    assert counts.max() > 12


def test_save_and_load_roundtrip(tmp_path, data):
    data.save(tmp_path)
    back = Dataset.load(tmp_path)
    assert len(back.accounts) == len(data.accounts)
    assert len(back.transfers) == len(data.transfers)
    assert back.accounts["ring_id"].fillna("").eq(data.accounts["ring_id"]).all()
    assert back.accounts["is_fraud"].sum() == data.accounts["is_fraud"].sum()


def test_zero_rings_config():
    cfg = small_gen_cfg()
    cfg.n_rings_per_type = {k: 0 for k in RING_TYPES}
    d = generate(cfg)
    assert d.accounts["is_fraud"].sum() == 0


def test_config_to_dict():
    assert GeneratorConfig().to_dict()["seed"] == 42
