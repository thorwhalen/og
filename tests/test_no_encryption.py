"""Asking for encryption raises an error that says what to do instead."""

import pytest

from og import daemon
from og.config import ConfigManager
from og.privacy import PrivacyControls, apply_privacy_config, create_privacy_config
from og.setup import SetupWizard


@pytest.mark.parametrize('password', [None, 'a password'])
def test_enabling_encryption_raises(password):
    privacy = PrivacyControls()
    with pytest.raises(NotImplementedError, match='encrypted disk or volume'):
        privacy.enable_encryption(password)
    assert not privacy.encryption_enabled


def test_encrypt_and_decrypt_do_not_hand_the_text_back():
    for method in (PrivacyControls().encrypt_data, PrivacyControls().decrypt_data):
        with pytest.raises(NotImplementedError):
            method('text')


def test_a_config_that_asks_for_encryption_raises_and_the_default_does_not():
    apply_privacy_config(PrivacyControls(), create_privacy_config())
    with pytest.raises(NotImplementedError):
        apply_privacy_config(PrivacyControls(), {'encryption_enabled': True})


def test_the_wizard_says_so_and_drops_an_earlier_setting(tmp_path, monkeypatch, capsys):
    wizard = SetupWizard.__new__(SetupWizard)  # the real __init__ opens the home folder's file
    wizard.config_manager = ConfigManager(str(tmp_path / 'config.json'))
    wizard.config = wizard.config_manager.config
    wizard.config.encryption_enabled, wizard.config.encryption_password = True, 'pw'
    answers = iter(['1', '0'])
    monkeypatch.setattr(wizard, 'get_input', lambda *args, **kwargs: next(answers))
    monkeypatch.setattr(wizard, 'clear_screen', lambda: None)
    monkeypatch.setattr(wizard, 'wait_for_enter', lambda: None)
    wizard.manage_privacy()
    assert 'og does not encrypt what it stores' in capsys.readouterr().out
    saved = ConfigManager(str(tmp_path / 'config.json')).config
    assert (saved.encryption_enabled, saved.encryption_password) == (False, '')


def test_a_config_that_asks_for_encryption_gets_a_notice(tmp_path):
    manager = ConfigManager(str(tmp_path / 'config.json'))
    assert manager.encryption_notice() == ''
    manager.set('encryption_enabled', True)
    notice = ConfigManager(str(tmp_path / 'config.json')).encryption_notice()
    assert 'og does not encrypt' in notice and 'og setup' in notice


@pytest.mark.parametrize('home', ['readable', 'broken'])
def test_the_daemon_gives_the_notice_and_starts(tmp_path, monkeypatch, capsys, home):
    started = []

    class Daemon:
        def __init__(self, **kwargs):
            pass

        def start(self):
            started.append(True)

    def manager():
        if home == 'broken':
            raise PermissionError('no config here')
        manager = ConfigManager(str(tmp_path / 'config.json'))
        manager.config.encryption_enabled = True
        return manager

    monkeypatch.setattr(daemon, 'OG', lambda **kwargs: None)
    monkeypatch.setattr(daemon, 'OGDaemon', Daemon)
    monkeypatch.setattr(daemon, 'ConfigManager', manager)
    monkeypatch.setattr('sys.argv', ['og', 'start'])
    daemon.cli()
    assert started == [True]
    assert ('og does not encrypt' in capsys.readouterr().out) == (home == 'readable')
