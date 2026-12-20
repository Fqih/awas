from awas.cli import load_dotenv, main

GOOD = "cameras:\n  - {id: a, source: 0}\nmodel_path: %s\n"


def test_dotenv_sets_missing_keys_and_skips_comments_and_blanks(tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\n\nTELEGRAM_BOT_TOKEN='abc'\nTELEGRAM_CHAT_ID=\"42\"\nEMPTY=\nNOEQUALS\n")
    env = {}
    load_dotenv(f, env)
    assert env == {"TELEGRAM_BOT_TOKEN": "abc", "TELEGRAM_CHAT_ID": "42"}


def test_dotenv_never_overrides_existing_environment(tmp_path):
    f = tmp_path / ".env"
    f.write_text("TELEGRAM_BOT_TOKEN=from-file\n")
    env = {"TELEGRAM_BOT_TOKEN": "from-shell"}
    load_dotenv(f, env)
    assert env["TELEGRAM_BOT_TOKEN"] == "from-shell"


def test_dotenv_missing_file_is_fine(tmp_path):
    env = {}
    load_dotenv(tmp_path / "nope", env)
    assert env == {}


def test_main_reports_bad_config_with_exit_code_2(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "missing.yaml")]) == 2
    assert "config error" in capsys.readouterr().err


def test_main_reports_missing_model_with_exit_code_2(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(GOOD % (tmp_path / "no_such_model"))
    assert main(["--config", str(cfg)]) == 2
    assert "model not found" in capsys.readouterr().err
