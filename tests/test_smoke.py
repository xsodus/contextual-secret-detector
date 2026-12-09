from context_redactor.smoke import main


def test_smoke(capsys):
    main(); assert 'fixture_only' in capsys.readouterr().out
