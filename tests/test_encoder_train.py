"""End-to-end tests for training, on a tiny database and a tiny model, on CPU.

These train for real, briefly. They check what a long run on a GPU cannot be
trusted to show by itself: that runs are recorded, that the test split is
never read, that a stale vocabulary is refused, that checkpoints come back
identical, and that the model actually learns on data where learning is easy.
"""

import hashlib
import json
import sys
import types
from collections import defaultdict
from collections.abc import Mapping

import pytest
import torch

import elenchus.corpus.dataset as dataset
import elenchus.evaluation.store as store
from elenchus.corpus.dataset import (
    CONTENT_KEY_CACHE,
    candidate_rows,
    content_key,
    eligible_rows,
    store_splits,
)
from elenchus.encoder import train as module
from elenchus.encoder.batching import pad
from elenchus.encoder.model import EncoderConfig
from elenchus.encoder.normalise import normalise
from elenchus.encoder.train import (
    ConfigConflict,
    Settings,
    StaleVocabulary,
    learning_rate,
    load_checkpoint,
    measure_checkpoint,
    train,
)
from elenchus.encoder.vocab import build_vocab, train_functions
from elenchus.evaluation.store import dataset_fingerprint

MNEMONICS = ["push", "pop", "xor", "imul", "shl", "shr", "add", "sub", "lea", "cmp",
             "test", "and", "or", "not", "neg", "inc", "dec", "sar", "rol", "ror"]


def approx_nested(expected):
    """pytest.approx at every level of a metrics mapping.

    Measurements nest (package_mean, per_package). pytest refuses nested
    mappings in approx, and before 9.2 an OrderedDict on the outside hid them
    from that check, so the inner values were compared exactly. Here every
    number is compared approximately and every key must match.
    """
    if isinstance(expected, Mapping):
        return {key: approx_nested(value) for key, value in expected.items()}
    return pytest.approx(expected)


def add_function(conn, package, name, level, body):
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO binaries (path, sha256, arch, imported_at) "
            "VALUES (?, ?, 'x', datetime('now'))",
            (f"/{package}{level}", package + level))
        binary_id = conn.execute("SELECT id FROM binaries WHERE sha256 = ?",
                                 (package + level,)).fetchone()[0]
        conn.execute(
            "INSERT OR IGNORE INTO corpus_binaries (binary_id, package, compiler, "
            "opt_level, stripped) VALUES (?, ?, 'gcc', ?, 1)",
            (binary_id, package, level))
        count = conn.execute("SELECT COUNT(*) FROM functions WHERE binary_id = ?",
                             (binary_id,)).fetchone()[0]
        fid = conn.execute(
            "INSERT INTO functions (binary_id, address, size, raw_name) "
            "VALUES (?, ?, 32, 'F')", (binary_id, 0x1000 + count)).lastrowid
        conn.execute(
            "INSERT INTO ground_truth (binary_id, function_id, address, name, "
            "return_type, param_types, decl_file, decl_line) "
            "VALUES (?, ?, ?, ?, 'int', '[]', ?, 1)",
            (binary_id, fid, 0x1000 + count, name, f"src/{package}.c"))
        listing = "\n".join(f"{i:x}\t{m}\tRAX RBX\t" for i, m in enumerate(body))
        conn.execute("INSERT INTO function_code VALUES (?, ?, ?, 32, ?, ?)",
                     (fid, binary_id, len(body), f"h{fid}", listing))


@pytest.fixture
def corpus(db):
    """Functions whose -O3 form is a recognisable rewrite of their -O0 form."""
    splits = {}
    for p, split in enumerate(["train", "train", "train", "val", "test"]):
        package = f"pkg{p}"
        splits[package] = split
        for f in range(8):
            # A (package, function) signature keeps every body distinct: the
            # dataset drops code that appears in more than one package.
            signature = [MNEMONICS[p], MNEMONICS[5 + f], MNEMONICS[(13 + p + f) % 20]]
            base = signature + [MNEMONICS[(p * 7 + f * 3 + k) % 20] for k in range(7)]
            add_function(db, package, f"fn{f}", "O0", base + ["push"] * 2)
            add_function(db, package, f"fn{f}", "O3", base[:9] + ["ret"])
    store_splits(db, splits)
    return db


@pytest.fixture
def vocab(corpus):
    functions = train_functions(corpus)
    return build_vocab(functions, min_functions=1,
                       source={"dataset_fingerprint": dataset_fingerprint(corpus)})


CONFIG = dict(max_len=32, d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0,
              embed_dim=16)


def settings(tmp_path, stage, **overrides):
    values = dict(stage=stage, out=str(tmp_path / stage), epochs=2, batch_size=4,
                  per_package=2, queue_size=8, warmup_steps=2, max_len=32,
                  patience=5, device="cpu", amp=False, lr=1e-3)
    return Settings(**(values | overrides))


def config(vocab):
    return EncoderConfig(vocab_size=len(vocab), pad_id=vocab.pad_id, **CONFIG)


def quiet(*_args, **_kwargs):
    pass


# ---------------------------------------------------------------- contrastive


def test_contrastive_training_runs_records_and_checkpoints(corpus, vocab, tmp_path):
    summary = train(corpus, vocab, settings(tmp_path, "contrastive"),
                    config(vocab), log=quiet)

    run = corpus.execute("SELECT kind, status, params FROM runs WHERE id = ?",
                         (summary["run_id"],)).fetchone()
    assert (run["kind"], run["status"]) == ("train", "ok")
    params = json.loads(run["params"])
    assert params["dataset"] == dataset_fingerprint(corpus)
    assert params["stage"] == "contrastive"

    assert (tmp_path / "contrastive" / "best.pt").exists()
    assert (tmp_path / "contrastive" / "summary.json").exists()
    measured = corpus.execute(
        "SELECT split, method FROM measurements WHERE run_id = ? ORDER BY method",
        (summary["run_id"],)).fetchall()
    assert [(m["split"], m["method"]) for m in measured] == [
        ("val", f"encoder-{summary['run_id']}"),
        ("val", f"encoder-{summary['run_id']}-start")]


def test_training_never_reads_the_test_split(corpus, vocab, tmp_path, monkeypatch):
    asked = []
    real_task, real_examples = module.retrieval_task, module.load_examples

    def spy_task(conn, split="test", *a, **k):
        asked.append(split)
        return real_task(conn, split, *a, **k)

    def spy_examples(conn, split="train", *a, **k):
        asked.append(split)
        return real_examples(conn, split, *a, **k)

    monkeypatch.setattr(module, "retrieval_task", spy_task)
    monkeypatch.setattr(module, "load_examples", spy_examples)
    train(corpus, vocab, settings(tmp_path, "contrastive"), config(vocab), log=quiet)
    train(corpus, vocab, settings(tmp_path, "mlm"), config(vocab), log=quiet)

    assert "test" not in asked
    assert set(asked) == {"train", "val"}


def test_a_vocabulary_from_another_dataset_is_refused(corpus, vocab, tmp_path):
    stale = build_vocab([(("p", "f", "g"), list(vocab.tokens[5:]))], min_functions=1,
                        source={"dataset_fingerprint": "someothercorpus"})
    with pytest.raises(StaleVocabulary) as refused:
        train(corpus, stale, settings(tmp_path, "contrastive"), log=quiet)
    trained = corpus.execute("SELECT COUNT(*) FROM runs WHERE kind = 'train'")
    assert trained.fetchone()[0] == 0

    # The wrong database is the likelier cause, and rebuilding the vocabulary
    # would strand the models trained on the right one: the message names the
    # database and asks about it before it mentions `elenchus vocab`.
    message = str(refused.value)
    path = next(row[2] for row in corpus.execute("PRAGMA database_list")
                if row[1] == "main")
    assert path and path in message
    assert "someothercorpus" in message and dataset_fingerprint(corpus) in message
    assert message.index("ELENCHUS_DB") < message.index("elenchus vocab")
    assert "Only if the data itself changed" in message


def test_a_run_that_fails_is_recorded_as_failed(corpus, vocab, tmp_path, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("loss exploded")

    monkeypatch.setattr(module, "info_nce", broken)
    with pytest.raises(RuntimeError):
        train(corpus, vocab, settings(tmp_path, "contrastive"), config(vocab), log=quiet)
    status = corpus.execute("SELECT status FROM runs WHERE kind = 'train'").fetchone()[0]
    assert status == "failed"


def test_the_model_learns_when_learning_is_easy(corpus, vocab, tmp_path):
    """Not a quality claim - a check that gradients flow and the loss moves."""
    torch.manual_seed(0)
    summary = train(corpus, vocab,
                    settings(tmp_path, "contrastive", epochs=15, queue_size=0,
                             patience=15),
                    config(vocab), log=quiet)
    losses = [h["train_loss"] for h in summary["history"] if h["epoch"] >= 0]
    assert len(losses) == 15
    assert losses[-1] < losses[0] * 0.7, losses


# ---------------------------------------------------------------- mlm and init


def test_mlm_then_contrastive_starts_from_the_pretrained_weights(corpus, vocab, tmp_path):
    mlm = train(corpus, vocab, settings(tmp_path, "mlm"), config(vocab), log=quiet)
    pretrained, _, _ = load_checkpoint(mlm["checkpoint"], vocab=vocab)

    captured = {}
    real_optimiser = module._optimiser

    def spy(model, s):
        captured["state"] = {k: v.clone() for k, v in model.state_dict().items()}
        return real_optimiser(model, s)

    module._optimiser = spy
    try:
        train(corpus, vocab, settings(tmp_path, "contrastive", init=mlm["checkpoint"]),
              log=quiet)
    finally:
        module._optimiser = real_optimiser

    for name, value in pretrained.state_dict().items():
        assert torch.equal(captured["state"][name], value), name


def test_a_checkpoint_comes_back_identical(corpus, vocab, tmp_path):
    summary = train(corpus, vocab, settings(tmp_path, "contrastive"), config(vocab),
                    log=quiet)
    model, loaded_vocab, meta = load_checkpoint(summary["checkpoint"], vocab=vocab)
    again, _, _ = load_checkpoint(summary["checkpoint"])
    assert loaded_vocab.tokens == vocab.tokens
    assert meta["stage"] == "contrastive" and meta["run_id"] == summary["run_id"]

    ids, mask = pad([[vocab.cls_id, 6, 7, 8]], vocab.pad_id)
    model.eval()
    again.eval()
    with torch.no_grad():
        assert torch.equal(model.embed(ids, mask), again.embed(ids, mask))


def test_loading_with_a_different_vocabulary_is_refused(corpus, vocab, tmp_path):
    summary = train(corpus, vocab, settings(tmp_path, "contrastive"), config(vocab),
                    log=quiet)
    other = build_vocab([(("p", "f", "g"), ["only", "these"])], min_functions=1)
    with pytest.raises(ValueError, match="different vocabulary"):
        load_checkpoint(summary["checkpoint"], vocab=other)


def test_a_trained_run_locks_the_split(corpus, vocab, tmp_path, monkeypatch):
    from elenchus import cli

    train(corpus, vocab, settings(tmp_path, "mlm"), config(vocab), log=quiet)
    monkeypatch.setattr(cli, "connect", lambda _p: corpus)
    monkeypatch.setattr(cli, "load_manifest", lambda _p: [])
    store_splits(corpus, {"pkg0": "test", "pkg1": "train", "pkg2": "train",
                          "pkg3": "val", "pkg4": "train"})
    code = cli.cmd_dataset(types.SimpleNamespace(db=":memory:", assign=True,
                                                 force=False, manifest=None))
    assert code == 1


# ---------------------------------------------------------------- schedule


def test_learning_rate_warms_up_then_decays_and_stays_positive():
    s = Settings(stage="mlm", out="x", lr=1.0, warmup_steps=10)
    rates = [learning_rate(step, s, total_steps=100) for step in range(100)]
    assert rates[0] < rates[9]
    assert rates[9] == pytest.approx(1.0)
    assert rates[99] < rates[50] < rates[10]
    assert min(rates) >= 0.1 - 1e-9


def test_an_unknown_stage_is_refused():
    with pytest.raises(ValueError):
        Settings(stage="finetune", out="x")


def test_training_passes_the_false_negative_mask_to_the_loss(corpus, vocab, tmp_path,
                                                            monkeypatch):
    """The mask being correct is tested elsewhere; this checks it is used."""
    seen = []
    real = module.info_nce

    def spy(q, k, t, false_negatives=None, **kwargs):
        seen.append(false_negatives)
        return real(q, k, t, false_negatives=false_negatives, **kwargs)

    monkeypatch.setattr(module, "info_nce", spy)
    train(corpus, vocab, settings(tmp_path, "contrastive"), config(vocab), log=quiet)

    assert seen and all(isinstance(m, torch.Tensor) and m.dtype == torch.bool
                        for m in seen)


def test_the_recorded_val_score_is_the_kept_checkpoints(corpus, vocab, tmp_path):
    from elenchus.evaluation.task import retrieval_task

    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=3),
                    config(vocab), log=quiet)
    queries, pool, gold = retrieval_task(corpus, split="val")
    again = measure_checkpoint(summary["checkpoint"], vocab, queries, pool, gold)

    stored = corpus.execute(
        "SELECT metrics FROM measurements WHERE run_id = ? AND method = ?",
        (summary["run_id"], f"encoder-{summary['run_id']}")).fetchone()[0]
    assert json.loads(stored) == approx_nested(again)
    assert again["mrr"] == pytest.approx(summary["best_val_mrr"])


def test_a_trained_checkpoint_joins_the_baselines_table(corpus, vocab, tmp_path,
                                                        monkeypatch, capsys):
    from elenchus import cli

    summary = train(corpus, vocab, settings(tmp_path, "contrastive"), config(vocab),
                    log=quiet)
    monkeypatch.setattr(cli, "connect", lambda _p: corpus)
    args = cli.build_parser().parse_args(
        ["baselines", "--split", "val", "--encoder", summary["checkpoint"]])
    args.db = ":memory:"

    assert cli.cmd_baselines(args) == 0
    out = capsys.readouterr().out
    assert f"encoder (run {summary['run_id']})" in out
    assert "bm25-mnemonic" in out
    assert "mrr per package" in out and "recall@10 per package" in out
    assert "mean over packages" in out


# ---------------------------------------------------------------- model size


def train_runs(conn):
    return conn.execute("SELECT COUNT(*) FROM runs WHERE kind = 'train'").fetchone()[0]


def recorded_params(conn, run_id):
    row = conn.execute("SELECT params FROM runs WHERE id = ?", (run_id,)).fetchone()
    return json.loads(row[0])


def test_a_new_model_takes_the_sizes_asked_for(corpus, vocab, tmp_path):
    asked = dict(d_model=48, n_layers=2, n_heads=4, d_ff=96, embed_dim=12,
                 dropout=0.0, pooling="cls")
    summary = train(corpus, vocab, settings(tmp_path, "mlm", max_steps=1, epochs=1),
                    log=quiet, overrides=asked)
    model, _, _ = load_checkpoint(summary["checkpoint"], vocab=vocab)
    for name, value in asked.items():
        assert getattr(model.config, name) == value, name
    assert model.config.max_len == 32
    assert recorded_params(corpus, summary["run_id"])["config"]["d_model"] == 48


def test_max_len_left_unset_is_the_models_own(corpus, vocab, tmp_path):
    summary = train(corpus, vocab,
                    settings(tmp_path, "mlm", max_len=None, max_steps=1, epochs=1),
                    config(vocab), log=quiet)
    params = recorded_params(corpus, summary["run_id"])
    assert params["settings"]["max_len"] == params["config"]["max_len"] == 32


def test_a_max_len_the_given_model_cannot_read_is_refused_before_a_run(corpus, vocab,
                                                                       tmp_path):
    with pytest.raises(ConfigConflict):
        train(corpus, vocab, settings(tmp_path, "mlm", max_len=64), config(vocab),
              log=quiet)
    assert train_runs(corpus) == 0


def test_max_len_given_twice_with_different_values_is_refused(corpus, vocab, tmp_path):
    with pytest.raises(ConfigConflict, match="twice"):
        train(corpus, vocab, settings(tmp_path, "mlm", max_len=32), log=quiet,
              overrides=dict(max_len=64))
    assert train_runs(corpus) == 0


@pytest.fixture
def pretrained(corpus, vocab, tmp_path):
    summary = train(corpus, vocab, settings(tmp_path, "mlm", max_steps=2, epochs=1),
                    config(vocab), log=quiet)
    return summary["checkpoint"]


@pytest.mark.parametrize("asked", [
    dict(d_model=64), dict(n_layers=2), dict(n_heads=1), dict(d_ff=128),
    dict(embed_dim=8), dict(max_len=16),
])
def test_init_refuses_a_shape_that_differs_from_the_checkpoint(corpus, vocab, tmp_path,
                                                               pretrained, asked):
    before = train_runs(corpus)
    s = settings(tmp_path, "contrastive", init=pretrained, max_len=None)
    with pytest.raises(ConfigConflict, match=next(iter(asked))):
        train(corpus, vocab, s, log=quiet, overrides=asked)
    assert train_runs(corpus) == before, "a refusal must not record a run"


def test_init_refuses_a_settings_max_len_the_checkpoint_cannot_read(corpus, vocab,
                                                                    tmp_path, pretrained):
    s = settings(tmp_path, "contrastive", init=pretrained, max_len=64)
    with pytest.raises(ConfigConflict, match="max_len"):
        train(corpus, vocab, s, log=quiet)


def test_init_accepts_its_own_shape_given_again(corpus, vocab, tmp_path, pretrained):
    s = settings(tmp_path, "contrastive", init=pretrained, max_steps=1, epochs=1)
    summary = train(corpus, vocab, s, log=quiet,
                    overrides=dict(d_model=32, n_heads=2, dropout=0.0))
    assert recorded_params(corpus, summary["run_id"])["init_changes"] == {}


def test_init_may_change_dropout_and_pooling_and_says_so(corpus, vocab, tmp_path,
                                                         pretrained, monkeypatch):
    weights, _, _ = load_checkpoint(pretrained, vocab=vocab)
    captured = {}
    real_optimiser = module._optimiser

    def spy(model, s):
        captured["model"] = model
        captured["state"] = {k: v.clone() for k, v in model.state_dict().items()}
        return real_optimiser(model, s)

    monkeypatch.setattr(module, "_optimiser", spy)
    lines = []
    s = settings(tmp_path, "contrastive", init=pretrained, max_steps=1, epochs=1)
    summary = train(corpus, vocab, s, log=lines.append,
                    overrides=dict(dropout=0.2, pooling="cls"))

    assert captured["model"].config.pooling == "cls"
    assert captured["model"].config.dropout == 0.2
    assert captured["model"].body.layers[0].dropout.p == 0.2
    for name, value in weights.state_dict().items():
        assert torch.equal(captured["state"][name], value), name
    assert recorded_params(corpus, summary["run_id"])["init_changes"] == {
        "dropout": [0.0, 0.2], "pooling": ["mean", "cls"]}
    assert any("pooling: mean" in line for line in lines)


def test_size_flags_reach_the_overrides_and_unset_ones_do_not():
    from elenchus import cli
    from elenchus.encoder.cli import size_overrides

    args = cli.build_parser().parse_args(
        ["train", "mlm", "--out", "m", "--d-model", "384", "--layers", "6",
         "--heads", "6", "--d-ff", "1536", "--embed-dim", "96", "--dropout", "0.2",
         "--pooling", "cls"])
    assert size_overrides(args) == dict(d_model=384, n_layers=6, n_heads=6, d_ff=1536,
                                        embed_dim=96, dropout=0.2, pooling="cls")
    bare = cli.build_parser().parse_args(["train", "mlm", "--out", "m"])
    assert size_overrides(bare) == {}
    assert bare.max_len is None


def test_the_defaults_in_the_size_help_are_the_real_defaults():
    """The help text states defaults it cannot import; keep them honest."""
    import re

    from elenchus import cli
    from elenchus.encoder.cli import SIZE_FLAGS

    parser = cli.build_parser()
    train_parser = next(a for a in parser._subparsers._group_actions[0].choices.values()
                        if a.prog.endswith(" train"))
    defaults = EncoderConfig(vocab_size=1)
    for action in train_parser._actions:
        flag = action.dest
        if flag in SIZE_FLAGS:
            stated = re.search(r"\(([^()]*)\)$", action.help).group(1)
            assert stated == str(getattr(defaults, SIZE_FLAGS[flag])), flag


def test_the_train_command_refuses_a_conflict_and_says_why(corpus, vocab, tmp_path,
                                                          pretrained, monkeypatch,
                                                          capsys):
    from elenchus import cli

    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    monkeypatch.setattr("elenchus.encoder.cli.connect", lambda _p: corpus)
    args = cli.build_parser().parse_args(
        ["train", "contrastive", "--out", str(tmp_path / "c"), "--init", pretrained,
         "--vocab", str(vocab_path), "--d-model", "64", "--device", "cpu"])
    args.db = ":memory:"
    assert args.func(args) == 1
    assert "d_model 32 in the checkpoint, 64 asked" in capsys.readouterr().out


# ---------------------------------------------------------------- gpu memory


def test_off_a_gpu_memory_is_recorded_as_none_never_zero(corpus, vocab, tmp_path):
    lines = []
    summary = train(corpus, vocab, settings(tmp_path, "mlm"), config(vocab),
                    log=lines.append)
    start, *trained = summary["history"]
    assert start["train_memory"] is None, "nothing was trained before the start"
    assert start["val_memory"] == {"allocated_gib": None, "reserved_gib": None}
    assert trained
    for entry in trained:
        assert entry["train_memory"] == {"allocated_gib": None, "reserved_gib": None}
        assert entry["val_memory"] == {"allocated_gib": None, "reserved_gib": None}
    assert summary["peak_allocated_gib"] is None
    assert summary["peak_reserved_gib"] is None
    assert recorded_params(corpus, summary["run_id"])["gpu"] is None
    assert not any("mem" in line for line in lines)


def test_the_probe_reads_cuda_peaks_in_gib_for_its_own_device(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats",
                        lambda d: calls.append(("reset", d)))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated",
                        lambda d: calls.append(("allocated", d)) or 3 * 1024 ** 3)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved",
                        lambda d: calls.append(("reserved", d)) or 4 * 1024 ** 3)
    card = types.SimpleNamespace(name="Card", total_memory=8 * 1024 ** 3)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: card)

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    probe = module.MemoryProbe("cuda:1")
    probe.reset()
    assert probe.read() == {"allocated_gib": 3.0, "reserved_gib": 4.0}
    assert probe.describe() == {"name": "Card", "total_gib": 8.0,
                                "allocator": "expandable_segments:True"}
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF")
    assert probe.describe()["allocator"] is None
    assert {device for _name, device in calls} == {torch.device("cuda:1")}
    assert [name for name, _device in calls] == ["reset", "allocated", "reserved"]


class FakeProbe:
    """Stands in for a GPU: every read is a new, larger peak."""

    events = []

    def __init__(self, device):
        self.readings = 0

    def reset(self):
        FakeProbe.events.append("reset")

    def read(self):
        self.readings += 1
        FakeProbe.events.append("read")
        return {"allocated_gib": float(self.readings),
                "reserved_gib": self.readings + 0.5}

    def describe(self):
        return {"name": "Fake", "total_gib": 8.0}


def test_each_epoch_measures_training_and_validation_apart(corpus, vocab, tmp_path,
                                                          monkeypatch):
    FakeProbe.events = []
    monkeypatch.setattr(module, "MemoryProbe", FakeProbe)
    real_step, real_evaluate = module._step, module.evaluate
    monkeypatch.setattr(module, "_step", lambda *a, **k: (
        FakeProbe.events.append("step"), real_step(*a, **k))[1])
    monkeypatch.setattr(module, "evaluate", lambda *a, **k: (
        FakeProbe.events.append("eval"), real_evaluate(*a, **k))[1])

    lines = []
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=2),
                    config(vocab), log=lines.append)

    # The start: reset, validation, read. Per epoch: reset, the steps, read |
    # reset, validation, read. (The kept checkpoint's final measurement
    # comes after, outside the probe.)
    compact = []
    for event in FakeProbe.events:
        if not (event == "step" and compact and compact[-1] == "step"):
            compact.append(event)
    epoch = ["reset", "step", "read", "reset", "eval", "read"]
    assert compact[:15] == ["reset", "eval", "read"] + epoch * 2

    start, first, second = summary["history"]
    assert start["train_memory"] is None
    assert start["val_memory"] == {"allocated_gib": 1.0, "reserved_gib": 1.5}
    assert first["train_memory"] == {"allocated_gib": 2.0, "reserved_gib": 2.5}
    assert first["val_memory"] == {"allocated_gib": 3.0, "reserved_gib": 3.5}
    assert second["val_memory"] == {"allocated_gib": 5.0, "reserved_gib": 5.5}
    assert summary["peak_allocated_gib"] == 5.0
    assert summary["peak_reserved_gib"] == 5.5
    assert recorded_params(corpus, summary["run_id"])["gpu"] == {"name": "Fake",
                                                                 "total_gib": 8.0}
    assert "mem val 1.00/1.50 GiB" in lines[1] and "mem train" not in lines[1]
    assert "mem train 2.00/2.50 val 3.00/3.50 GiB" in lines[2]
    written = json.loads((tmp_path / "contrastive" / "summary.json").read_text())
    assert written["peak_allocated_gib"] == 5.0
    assert written["history"][1]["val_memory"]["reserved_gib"] == 3.5


def test_the_train_command_prints_the_peak_only_when_there_is_one(monkeypatch, capsys,
                                                                 tmp_path):
    from elenchus import cli
    from elenchus.encoder import vocab as vocab_module

    monkeypatch.setattr("elenchus.encoder.cli.connect", lambda _p: None)
    monkeypatch.setattr(vocab_module.Vocab, "load", staticmethod(lambda _p: None))
    args = cli.build_parser().parse_args(["train", "mlm", "--out", str(tmp_path)])
    args.db = ":memory:"
    base = {"best_epoch": 0, "best_val_loss": 2.0, "checkpoint": "x/best.pt"}

    for peak, shown in ((None, False), (2.25, True)):
        summary = base | {"peak_allocated_gib": peak,
                          "peak_reserved_gib": None if peak is None else 3.5}
        monkeypatch.setattr(module, "train", lambda *a, _s=summary, **k: _s)
        assert args.func(args) == 0
        out = capsys.readouterr().out
        assert ("peak memory : 2.25 GiB allocated, 3.50 GiB reserved" in out) == shown
        assert ("peak memory" in out) == shown


# ---------------------------------------------------------------- the start


def test_the_start_is_measured_before_the_first_step(corpus, vocab, tmp_path,
                                                     monkeypatch):
    order = []
    real_step, real_evaluate = module._step, module.evaluate
    monkeypatch.setattr(module, "_step", lambda *a, **k: (
        order.append("step"), real_step(*a, **k))[1])
    monkeypatch.setattr(module, "evaluate", lambda *a, **k: (
        order.append("eval"), real_evaluate(*a, **k))[1])
    lines = []
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=1),
                    config(vocab), log=lines.append)

    assert order[0] == "eval" and order[1] == "step"
    assert summary["history"][0]["epoch"] == -1
    assert summary["history"][0]["mrr"] == summary["start_val_mrr"]
    assert lines[1].startswith("start ")


def test_the_start_score_belongs_to_the_starting_weights(corpus, vocab, tmp_path,
                                                        pretrained):
    """Started from a checkpoint, the start is that checkpoint's own score."""
    from elenchus.evaluation.task import retrieval_task

    summary = train(corpus, vocab,
                    settings(tmp_path, "contrastive", init=pretrained, epochs=1),
                    log=quiet)
    queries, pool, gold = retrieval_task(corpus, split="val")
    expected = measure_checkpoint(pretrained, vocab, queries, pool, gold)

    assert summary["start_val_metrics"] == approx_nested(expected)
    stored = corpus.execute(
        "SELECT metrics FROM measurements WHERE run_id = ? AND method = ?",
        (summary["run_id"], f"encoder-{summary['run_id']}-start")).fetchone()[0]
    assert json.loads(stored) == approx_nested(expected)


def test_the_start_is_never_kept_as_the_best_checkpoint(corpus, vocab, tmp_path,
                                                        monkeypatch):
    """Even when training only makes things worse, best.pt is a trained epoch:
    the start is a reference, and its weights are not the run's to keep."""
    scores = iter([0.9, 0.1, 0.2])
    monkeypatch.setattr(module, "evaluate", lambda *a, **k: {
        "queries": 1, "pool": 1, "recall@1": 0.0, "recall@10": 0.0,
        "mrr": next(scores, 0.2), "median_rank": 1})
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=2),
                    config(vocab), log=quiet)
    assert summary["start_val_mrr"] == 0.9
    assert summary["best_epoch"] == 1 and summary["best_val_mrr"] == 0.2
    kept = torch.load(tmp_path / "contrastive" / "best.pt", weights_only=False)
    assert kept["meta"]["epoch"] == 1


@pytest.mark.parametrize("stage, metric", [("mlm", "loss"), ("contrastive", "mrr")])
def test_max_steps_zero_measures_the_start_and_trains_nothing(corpus, vocab, tmp_path,
                                                             monkeypatch, stage, metric):
    """0 used to read as "no limit" and trained a full run."""
    steps = []
    real_step = module._step
    monkeypatch.setattr(module, "_step", lambda *a, **k: (
        steps.append(1), real_step(*a, **k))[1])
    summary = train(corpus, vocab, settings(tmp_path, stage, max_steps=0),
                    config(vocab), log=quiet)

    assert steps == []
    assert summary["checkpoint"] is None and summary["best_epoch"] is None
    assert summary[f"start_val_{metric}"] is not None
    assert [h["epoch"] for h in summary["history"]] == [-1]
    assert not (tmp_path / stage / "best.pt").exists()
    assert not (tmp_path / stage / "last.pt").exists()
    run = corpus.execute("SELECT status FROM runs WHERE id = ?",
                         (summary["run_id"],)).fetchone()
    assert run["status"] == "ok"
    methods = [r["method"] for r in corpus.execute(
        "SELECT method FROM measurements WHERE run_id = ?", (summary["run_id"],))]
    assert methods == ([f"encoder-{summary['run_id']}-start"]
                       if stage == "contrastive" else [])


def test_a_step_cap_stops_exactly_there(corpus, vocab, tmp_path, monkeypatch):
    steps = []
    real_step = module._step
    monkeypatch.setattr(module, "_step", lambda *a, **k: (
        steps.append(1), real_step(*a, **k))[1])
    summary = train(corpus, vocab, settings(tmp_path, "mlm", max_steps=3, epochs=5),
                    config(vocab), log=quiet)
    assert len(steps) == 3
    assert [h["epoch"] for h in summary["history"]] == [-1, 0]


def test_a_run_says_which_epoch_the_package_mean_would_keep(corpus, vocab, tmp_path,
                                                          monkeypatch):
    """Epoch 0 wins over queries, epoch 1 over packages: both are recorded."""
    scores = iter([(0.05, 0.05), (0.50, 0.20), (0.40, 0.60)])

    def fake(*a, **k):
        mrr, package_mrr = next(scores, (0.40, 0.60))
        return {"queries": 1, "pool": 1, "recall@1": 0.0, "recall@10": 0.0, "mrr": mrr,
                "median_rank": 1,
                "package_mean": {"packages": 2, "recall@1": 0.0, "recall@10": 0.0,
                                 "mrr": package_mrr}}

    monkeypatch.setattr(module, "evaluate", fake)
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=2,
                                            patience=5), config(vocab), log=quiet)

    assert [h["package_mrr"] for h in summary["history"]] == [0.05, 0.20, 0.60]
    assert summary["best_epoch"] == 0
    assert summary["best_epoch_by_package_mrr"] == 1


def test_measuring_only_the_start_names_no_epoch_for_either_criterion(corpus, vocab,
                                                                      tmp_path):
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", max_steps=0),
                    config(vocab), log=quiet)
    assert summary["best_epoch_by_package_mrr"] is None
    assert summary["history"][0]["package_mrr"] is not None


def test_a_run_counts_the_level_pairs_it_drew(corpus, vocab, tmp_path):
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=2),
                    config(vocab), log=quiet)
    start, *trained = summary["history"]
    assert "pairs" not in start
    for entry in trained:
        # The test corpus has -O0 and -O3 only; 24 train functions, batches of 4.
        assert entry["pairs"] == {"O0-O3": 24}


def test_the_eval_pair_share_reaches_the_sampler_and_the_record(corpus, vocab, tmp_path,
                                                               monkeypatch):
    seen = {}
    real = module.PairSampler

    def spy(*a, **k):
        seen["share"] = k.get("eval_pair_share")
        return real(*a, **k)

    monkeypatch.setattr(module, "PairSampler", spy)
    summary = train(corpus, vocab,
                    settings(tmp_path, "contrastive", max_steps=1, eval_pair_share=0.7),
                    config(vocab), log=quiet)
    assert seen["share"] == 0.7
    recorded = recorded_params(corpus, summary["run_id"])
    assert recorded["settings"]["eval_pair_share"] == 0.7


@pytest.mark.parametrize("stage", ["mlm", "contrastive"])
@pytest.mark.parametrize("fraction, unit, identities, packages",
                         [(0.5, "identity", 12, 3), (0.34, "package", 8, 1)])
def test_a_train_fraction_trains_on_that_subset_and_says_so(corpus, vocab, tmp_path,
                                                            monkeypatch, stage, fraction,
                                                            unit, identities, packages):
    """The test corpus: 3 train packages of 8 functions, each at two levels."""
    given = {}
    for name in ("MaskedSampler", "PairSampler"):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda examples, *a, _real=real, **k: (
            given.setdefault("examples", examples), _real(examples, *a, **k))[1])
    lines = []
    summary = train(corpus, vocab,
                    settings(tmp_path, stage, max_steps=1, train_fraction=fraction,
                             train_unit=unit), config(vocab), log=lines.append)

    kept = given["examples"]
    assert len({e.identity for e in kept}) == identities
    assert len({e.identity[0] for e in kept}) == packages
    assert summary["train_subset"] == {"rows": 2 * identities, "identities": identities,
                                       "packages": packages, "of_rows": 48,
                                       "of_identities": 24, "of_packages": 3}
    heading = f"train subset ({fraction:g} by {unit})"
    assert any(line.startswith(heading) for line in lines)
    written = json.loads((tmp_path / stage / "summary.json").read_text())
    assert written["train_subset"]["identities"] == identities


def test_without_a_fraction_all_of_train_is_used_and_nothing_is_logged(corpus, vocab,
                                                                      tmp_path):
    lines = []
    summary = train(corpus, vocab, settings(tmp_path, "mlm", max_steps=1),
                    config(vocab), log=lines.append)
    assert summary["train_subset"]["identities"] == summary["train_subset"][
        "of_identities"] == 24
    assert not any("train subset" in line for line in lines)


@pytest.mark.parametrize("field, value", [("train_fraction", 0.0),
                                          ("train_fraction", 1.5),
                                          ("train_unit", "file"),
                                          ("eval_pair_share", 2.0)])
def test_impossible_data_settings_are_refused(field, value):
    with pytest.raises(ValueError, match=field):
        Settings(stage="contrastive", out="x", **{field: value})


def test_the_data_flags_reach_the_settings(monkeypatch, tmp_path):
    from elenchus import cli
    from elenchus.encoder import vocab as vocab_module

    monkeypatch.setattr("elenchus.encoder.cli.connect", lambda _p: None)
    monkeypatch.setattr(vocab_module.Vocab, "load", staticmethod(lambda _p: None))
    captured = {}
    monkeypatch.setattr(module, "train", lambda conn, vocab, s, **k: (
        captured.setdefault("settings", s), {"checkpoint": None, "best_epoch": None})[1])
    args = cli.build_parser().parse_args(
        ["train", "contrastive", "--out", str(tmp_path), "--train-fraction", "0.25",
         "--train-unit", "package", "--eval-pair-share", "0.5"])
    args.db = ":memory:"
    args.func(args)
    s = captured["settings"]
    assert (s.train_fraction, s.train_unit, s.eval_pair_share) == (0.25, "package", 0.5)
    bare = cli.build_parser().parse_args(["train", "mlm", "--out", "m"])
    assert (bare.train_fraction, bare.train_unit, bare.eval_pair_share) == (
        None, "identity", None)


def test_a_negative_step_cap_is_refused():
    with pytest.raises(ValueError, match="max_steps"):
        Settings(stage="mlm", out="x", max_steps=-1)


def test_the_train_command_reports_the_start_and_an_untrained_run(monkeypatch, capsys,
                                                                  tmp_path):
    from elenchus import cli
    from elenchus.encoder import vocab as vocab_module

    monkeypatch.setattr("elenchus.encoder.cli.connect", lambda _p: None)
    monkeypatch.setattr(vocab_module.Vocab, "load", staticmethod(lambda _p: None))
    args = cli.build_parser().parse_args(["train", "contrastive", "--out", str(tmp_path)])
    args.db = ":memory:"
    start = {"queries": 5, "pool": 5, "recall@1": 0.2, "recall@10": 0.4, "mrr": 0.3,
             "median_rank": 2, "package_mean": {"packages": 2, "recall@1": 0.1,
                                                "recall@10": 0.3, "mrr": 0.25}}
    untrained = {"start_val_mrr": 0.3, "start_val_metrics": start, "best_epoch": None,
                 "best_val_mrr": None, "checkpoint": None, "peak_allocated_gib": None}
    monkeypatch.setattr(module, "train", lambda *a, **k: untrained)

    assert args.func(args) == 0
    out = capsys.readouterr().out
    assert "start_val_mrr: 0.3000  (before training)" in out
    assert "start val   : recall@1 0.200  recall@10 0.400  mrr 0.300" in out
    assert "(mean over 2 packages)" in out
    assert "trained     : nothing (--max-steps 0)" in out
    assert "checkpoint" not in out and "best epoch" not in out


@pytest.mark.parametrize("by_package, verdict", [(3, "the same"),
                                                 (1, "DIFFERENT from 3")])
def test_the_train_command_says_whether_the_criteria_agree(monkeypatch, capsys,
                                                         tmp_path, by_package, verdict):
    from elenchus import cli
    from elenchus.encoder import vocab as vocab_module

    monkeypatch.setattr("elenchus.encoder.cli.connect", lambda _p: None)
    monkeypatch.setattr(vocab_module.Vocab, "load", staticmethod(lambda _p: None))
    args = cli.build_parser().parse_args(["train", "contrastive", "--out", str(tmp_path)])
    args.db = ":memory:"
    metrics = {"recall@1": 0.1, "recall@10": 0.2, "mrr": 0.15}
    trained = {"start_val_mrr": 0.03, "best_epoch": 3, "best_val_mrr": 0.15,
               "best_val_metrics": metrics, "best_epoch_by_package_mrr": by_package,
               "checkpoint": "x/best.pt", "peak_allocated_gib": None}
    monkeypatch.setattr(module, "train", lambda *a, **k: trained)

    assert args.func(args) == 0
    assert f"by packages : epoch {by_package} would be kept ({verdict})" in (
        capsys.readouterr().out)


def test_the_train_command_parses_its_stages():
    from elenchus import cli

    args = cli.build_parser().parse_args(
        ["train", "contrastive", "--out", "models/c", "--init", "models/m/best.pt",
         "--max-steps", "5"])
    assert (args.stage, args.init, args.max_steps) == (
        "contrastive", "models/m/best.pt", 5)
    assert args.func.__name__ == "cmd_train"

# ---------------------------------------------------------------- one read, one key
# A training run read and deduplicated every eligible row four times - two
# fingerprints, train, val - and each dedup normalised every listing twice:
# 31.6 s a call on the 48-package corpus, ~150 s before the first step of a
# 25 s smoke epoch. content_key now remembers each listing's key and train()
# reads the candidates once. These pin that the rows chosen are the same and
# that the work is not repeated.


@pytest.fixture
def cold_cache():
    content_key.cache_clear()
    yield
    content_key.cache_clear()


def listing(*mnemonics):
    return "\n".join(f"{0x1000 + i:x}\t{m}\tRAX RBX\t" for i, m in enumerate(mnemonics))


def test_a_listing_is_normalised_once_however_often_it_is_keyed(cold_cache, monkeypatch):
    calls = []
    monkeypatch.setattr(dataset, "normalise",
                        lambda text: calls.append(text) or normalise(text))
    text = listing("push", "xor", "ret")
    first = content_key(text)
    again = content_key("".join(list(text)))  # an equal string, another object
    assert first == again
    assert len(calls) == 1


def test_the_key_is_still_the_hash_of_the_normalised_tokens(cold_cache):
    text = listing("push", "imul", "ret")
    expected = hashlib.sha256(" ".join(normalise(text)).encode()).hexdigest()
    assert content_key(text) == expected


def test_the_cache_is_bounded():
    assert content_key.cache_info().maxsize == CONTENT_KEY_CACHE >= 200_000


def reference_eligible(rows):
    """The dedup rule written out from scratch, without the cache."""
    def key(text):
        return hashlib.sha256(" ".join(normalise(text)).encode()).hexdigest()

    packages = defaultdict(set)
    for row in rows:
        packages[key(row["listing"])].add(row["package"])
    return [row["function_id"] for row in rows if len(packages[key(row["listing"])]) == 1]


def test_eligible_rows_choose_what_the_rule_chooses_cold_and_warm(cold_cache, db):
    body = [MNEMONICS[i] for i in range(10)]
    add_function(db, "one", "wrapper", "O0", body)          # shared: both dropped
    add_function(db, "two", "wrapper", "O0", body)
    add_function(db, "one", "own", "O0", [MNEMONICS[i] for i in range(3, 14)])
    add_function(db, "two", "own", "O3", [MNEMONICS[i] for i in range(5, 16)])
    rows = candidate_rows(db)
    expected = reference_eligible(rows)
    assert len(expected) == 2, "the fixture must contain a cross-package duplicate"

    cold = [row["function_id"] for row in eligible_rows(db, rows)]
    warm = [row["function_id"] for row in eligible_rows(db)]
    assert cold == warm == expected


def patch_everywhere(monkeypatch, original, replacement):
    for loaded in list(sys.modules.values()):
        if getattr(loaded, "__name__", "").startswith("elenchus"):
            for name, value in list(vars(loaded).items()):
                if value is original:
                    monkeypatch.setattr(loaded, name, replacement)


@pytest.mark.parametrize("stage", ["mlm", "contrastive"])
def test_a_training_run_reads_the_candidates_once(corpus, vocab, tmp_path,
                                                   monkeypatch, stage):
    reads = []
    real = dataset.candidate_rows
    patch_everywhere(monkeypatch, real, lambda conn: reads.append(1) or real(conn))
    train(corpus, vocab, settings(tmp_path, stage, max_steps=0),
                       config(vocab), log=quiet)
    assert len(reads) == 1


@pytest.mark.parametrize("stage", ["mlm", "contrastive"])
def test_every_stage_of_a_run_works_from_that_one_list(corpus, vocab, tmp_path,
                                                       monkeypatch, stage):
    received = []
    real = dataset.eligible_rows

    def spy(conn, rows=None):
        received.append(rows)
        return real(conn, rows)

    patch_everywhere(monkeypatch, real, spy)
    real_fingerprint = store.dataset_fingerprint
    patch_everywhere(monkeypatch, real_fingerprint,
                     lambda conn, rows=None: received.append(rows) or
                     real_fingerprint(conn, rows))
    train(corpus, vocab, settings(tmp_path, stage, max_steps=0),
                       config(vocab), log=quiet)

    assert received, "nothing was traced"
    assert all(rows is received[0] for rows in received)
    assert received[0] is not None


# ------------------------------------------------ validating every N steps


def weights_digest(path):
    state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(state[name].numpy().tobytes())
    return digest.hexdigest()


def count_calls(monkeypatch, name):
    calls = []
    real = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    return calls


# The test corpus gives 6 contrastive steps and 12 MLM steps per epoch.
@pytest.mark.parametrize("stage, per_epoch", [("contrastive", 6), ("mlm", 12)])
@pytest.mark.parametrize("every", [4, 5])
def test_validation_falls_every_n_steps_across_epochs(corpus, vocab, tmp_path,
                                                     monkeypatch, stage, per_epoch,
                                                     every):
    steps = count_calls(monkeypatch, "_step")
    summary = train(corpus, vocab, settings(tmp_path, stage, epochs=2, eval_every=every),
                    config(vocab), log=quiet)
    total = 2 * per_epoch
    expected = list(range(0, total, every))[1:] + [total]
    assert len(steps) == total
    assert [h["step"] for h in summary["history"]] == [0] + expected
    assert [h["epoch"] for h in summary["history"]] == list(range(-1, len(expected)))


def test_a_stream_that_ends_on_a_period_boundary_adds_no_empty_validation(
        corpus, vocab, tmp_path, monkeypatch):
    evaluations = count_calls(monkeypatch, "evaluate")
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=2,
                                            eval_every=6), config(vocab), log=quiet)
    assert [h["step"] for h in summary["history"]] == [0, 6, 12]
    # the start, two periods, and the kept checkpoint measured afterwards
    assert len(evaluations) == 4
    assert summary["best_val_metrics"] is not None


def test_a_step_cap_ends_the_last_period_early(corpus, vocab, tmp_path, monkeypatch):
    steps = count_calls(monkeypatch, "_step")
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=5,
                                            max_steps=10, eval_every=4),
                    config(vocab), log=quiet)
    assert len(steps) == 10
    assert [h["step"] for h in summary["history"]] == [0, 4, 8, 10]


@pytest.mark.parametrize("stage", ["contrastive", "mlm"])
def test_where_validation_falls_does_not_change_training(corpus, vocab, tmp_path, stage):
    """The same steps, validated after each epoch, every 4 and every 5 steps."""
    finals = []
    for name, every in (("epochs", None), ("every-4", 4), ("every-5", 5)):
        summary = train(corpus, vocab, settings(tmp_path / name, stage, epochs=2,
                                                patience=100, eval_every=every),
                        config(vocab), log=quiet)
        finals.append(weights_digest(tmp_path / name / stage / "last.pt"))
        losses = [h["train_loss"] for h in summary["history"][1:]]
        assert all(loss is not None for loss in losses)
    assert finals[0] == finals[1] == finals[2]


def test_validating_once_per_epoch_by_steps_is_the_epoch_schedule(corpus, vocab,
                                                                  tmp_path):
    runs = {}
    for name, every in (("epochs", None), ("steps", 6)):
        summary = train(corpus, vocab, settings(tmp_path / name, "contrastive", epochs=3,
                                                eval_every=every), config(vocab),
                        log=quiet)
        runs[name] = ([{k: v for k, v in h.items() if k != "seconds"}
                       for h in summary["history"]],
                      weights_digest(tmp_path / name / "contrastive" / "best.pt"))
    assert runs["epochs"] == runs["steps"]


def test_patience_counts_validations_when_validating_by_steps(corpus, vocab, tmp_path,
                                                             monkeypatch):
    scores = iter([0.1, 0.5, 0.4, 0.3, 0.2, 0.9])

    def fake(*a, **k):
        return {"queries": 1, "pool": 1, "recall@1": 0.0, "recall@10": 0.0,
                "mrr": next(scores, 0.0), "median_rank": 1}

    monkeypatch.setattr(module, "evaluate", fake)
    lines = []
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=5,
                                            eval_every=2, patience=3),
                    config(vocab), log=lines.append)
    # start 0.1; step 2 0.5 kept; 0.4, 0.3, 0.2 do not improve: stop at step 8
    assert [h["step"] for h in summary["history"]] == [0, 2, 4, 6, 8]
    assert summary["best_epoch"] == 0
    assert "no improvement for 3 validations; stopping" in lines
    assert any(line.startswith("eval   0  step      2") for line in lines)


def test_each_period_counts_the_pairs_it_drew(corpus, vocab, tmp_path):
    summary = train(corpus, vocab, settings(tmp_path, "contrastive", epochs=2,
                                            eval_every=4), config(vocab), log=quiet)
    # batches of 4: 4 steps draw 16 pairs, the short last period (12 = 4+4+4) too
    assert [sum(h["pairs"].values()) for h in summary["history"][1:]] == [16, 16, 16]


def test_an_impossible_validation_interval_is_refused():
    with pytest.raises(ValueError, match="eval_every"):
        Settings(stage="contrastive", out="x", eval_every=0)


def test_the_eval_every_flag_reaches_the_settings_and_the_report(monkeypatch, capsys,
                                                                 tmp_path):
    from elenchus import cli
    from elenchus.encoder import vocab as vocab_module

    monkeypatch.setattr("elenchus.encoder.cli.connect", lambda _p: None)
    monkeypatch.setattr(vocab_module.Vocab, "load", staticmethod(lambda _p: None))
    captured = {}
    trained = {"start_val_mrr": 0.03, "best_epoch": 1, "best_val_mrr": 0.2,
               "checkpoint": "x/best.pt", "peak_allocated_gib": None,
               "history": [{"epoch": -1, "step": 0}, {"epoch": 0, "step": 172},
                           {"epoch": 1, "step": 344}]}
    monkeypatch.setattr(module, "train", lambda conn, vocab, s, **k: (
        captured.setdefault("settings", s), trained)[1])
    args = cli.build_parser().parse_args(
        ["train", "contrastive", "--out", str(tmp_path), "--eval-every", "172"])
    args.db = ":memory:"
    assert args.func(args) == 0
    assert captured["settings"].eval_every == 172
    assert "best epoch  : 1  (step 344)" in capsys.readouterr().out
    bare = cli.build_parser().parse_args(["train", "mlm", "--out", "m"])
    assert bare.eval_every is None


# ------------------------------------------------ activation checkpointing


@pytest.mark.parametrize("stage", ["contrastive", "mlm"])
def test_a_run_with_recomputed_layers_trains_identically_and_says_so(corpus, vocab,
                                                                     tmp_path, stage):
    finals, logs = [], []
    for name, recompute in (("stored", False), ("recomputed", True)):
        lines = []
        summary = train(corpus, vocab, settings(tmp_path / name, stage, epochs=2,
                                                checkpoint_activations=recompute),
                        config(vocab), log=lines.append)
        finals.append((weights_digest(tmp_path / name / stage / "last.pt"),
                       [h["train_loss"] for h in summary["history"][1:]]))
        logs.append(lines)
        recorded = recorded_params(corpus, summary["run_id"])["settings"]
        assert recorded["checkpoint_activations"] is recompute
    assert finals[0] == finals[1]
    assert not any("activation checkpointing" in line for line in logs[0])
    assert any("activation checkpointing" in line for line in logs[1])


def test_training_turns_recomputation_on_in_the_model_it_trains(corpus, vocab, tmp_path,
                                                                monkeypatch):
    seen = []
    real = module.build_model

    def spy(*a, **k):
        model, *rest = real(*a, **k)
        original = model.hidden

        def hidden(ids, mask):
            seen.append(model.checkpoint_layers)
            return original(ids, mask)

        model.hidden = hidden
        return (model, *rest)

    monkeypatch.setattr(module, "build_model", spy)
    train(corpus, vocab, settings(tmp_path, "contrastive", max_steps=1,
                                  checkpoint_activations=True), config(vocab), log=quiet)
    assert seen and all(seen)


def test_the_checkpoint_activations_flag_reaches_the_settings(monkeypatch, tmp_path):
    from elenchus import cli
    from elenchus.encoder import vocab as vocab_module

    monkeypatch.setattr("elenchus.encoder.cli.connect", lambda _p: None)
    monkeypatch.setattr(vocab_module.Vocab, "load", staticmethod(lambda _p: None))
    captured = {}
    monkeypatch.setattr(module, "train", lambda conn, vocab, s, **k: (
        captured.setdefault("settings", s), {"checkpoint": None, "best_epoch": None})[1])
    args = cli.build_parser().parse_args(
        ["train", "mlm", "--out", str(tmp_path), "--checkpoint-activations"])
    args.db = ":memory:"
    args.func(args)
    assert captured["settings"].checkpoint_activations is True
    bare = cli.build_parser().parse_args(["train", "mlm", "--out", "m"])
    assert bare.checkpoint_activations is False
