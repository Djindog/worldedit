from src import paths


def test_strategy_c_translator_path(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    checkpoints = tmp_path / "checkpoints"
    fallback = checkpoints / "pixel_translator_v3/translator_best.pt"
    current = checkpoints / "pixel_translator_v3_1/translator_best.pt"

    assert paths.strategy_c_translator_path() == fallback
    fallback.parent.mkdir(parents=True)
    fallback.touch()
    assert paths.strategy_c_translator_path() == fallback
    current.parent.mkdir()
    current.touch()
    assert paths.strategy_c_translator_path() == current


def test_strategy_c_decoder_path(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path)
    directory = tmp_path / "checkpoints/vae_decoder_pixelart"
    fallback = directory / "decoder_fp16.pt"
    strategy_c = directory / "decoder_strategy_c_fp16.pt"
    wave8 = directory / "decoder_strategy_c_w8_fp16.pt"
    wave9 = directory / "decoder_strategy_c_native128_fp16.pt"

    assert paths.strategy_c_decoder_path() == fallback
    directory.mkdir(parents=True)
    fallback.touch()
    strategy_c.mkdir()
    wave8.mkdir()
    wave9.mkdir()
    assert paths.strategy_c_decoder_path() == fallback
    strategy_c.rmdir()
    strategy_c.touch()
    assert paths.strategy_c_decoder_path() == strategy_c
    wave8.rmdir()
    wave8.touch()
    assert paths.strategy_c_decoder_path() == wave8
    wave9.rmdir()
    wave9.touch()
    assert paths.strategy_c_decoder_path() == wave9
