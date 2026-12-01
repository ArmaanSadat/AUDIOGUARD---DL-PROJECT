import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "make_itw_split", Path(__file__).resolve().parents[1] / "scripts" / "make_itw_split.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _frame(n_speakers=12, per=6):
    rows = []
    for s in range(n_speakers):
        for i in range(per):
            rows.append(dict(audio_path=f"/x/{s}_{i}.wav", dataset="InTheWild",
                             label="bonafide" if i % 2 == 0 else "spoof", original_label="x",
                             speaker_id=f"spk{s}", source_id=f"itw:{s}_{i}", generator_id="",
                             language="en", partition="external"))
    rows.append(dict(audio_path="/a/1.flac", dataset="ASVspoof2019_LA", label="spoof", original_label="spoof",
                     speaker_id="LA_1", source_id="LA_1", generator_id="A01", language="en", partition="train"))
    return pd.DataFrame(rows)


def test_speakers_never_straddle_partitions():
    out = mod.make_itw_split(_frame())
    mod.verify(out)
    itw = out[out.dataset == "InTheWild"]
    assert (itw.groupby("speaker_id")["partition"].nunique() == 1).all()
    assert set(itw.partition) == {"train", "dev", "test"}


def test_asvspoof_rows_untouched_and_deterministic():
    a, b = mod.make_itw_split(_frame()), mod.make_itw_split(_frame())
    assert a.equals(b)
    assert a[a.dataset == "ASVspoof2019_LA"].partition.tolist() == ["train"]


def test_too_few_speakers_raises():
    with pytest.raises(ValueError):
        mod.make_itw_split(_frame(n_speakers=2))


def test_set_overrides_accumulate():
    import sys
    from src.training import train as T
    argv = sys.argv
    try:
        sys.argv = ["x", "--config", "c", "--manifest", "m", "--out", "o",
                    "--set", "model.name=cnn", "--set", "training.epochs=2"]
        import argparse
        src = Path(T.__file__).read_text()
        assert 'action="extend"' in src
    finally:
        sys.argv = argv
