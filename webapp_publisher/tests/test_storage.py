"""Storage sign-in. Nothing here touches Azure: the SDK classes are stubbed."""
import os

import azure.identity
import azure.storage.blob
import pytest

from webapp_publisher import storage


class FakeContainerClient:
    def __init__(self, account_url, container, credential=None):
        self.how, self.url, self.container, self.credential = "url", account_url, container, credential

    @classmethod
    def from_connection_string(cls, conn, container):
        c = cls(None, container)
        c.how, c.conn = "conn", conn
        return c


class FakeCredential:
    pass


@pytest.fixture
def fake_sdk(monkeypatch):
    monkeypatch.setattr(azure.storage.blob, "ContainerClient", FakeContainerClient)
    monkeypatch.setattr(azure.identity, "DefaultAzureCredential", FakeCredential)


def test_account_url_signs_in_by_identity_with_no_key(fake_sdk):
    c = storage.container_client("bundles", account_url="https://acct.blob.core.windows.net")
    assert c.how == "url"
    assert c.url == "https://acct.blob.core.windows.net" and c.container == "bundles"
    assert isinstance(c.credential, FakeCredential)


def test_connection_string_wins_when_set(fake_sdk):
    c = storage.container_client("bundles", connection_string="UseDevelopmentStorage=true",
                                 account_url="https://acct.blob.core.windows.net")
    assert c.how == "conn" and c.conn == "UseDevelopmentStorage=true"


def test_no_storage_setting_is_refused_naming_both_options():
    with pytest.raises(ValueError) as e:
        storage.require_storage(storage.storage_settings({}), "Uploading the bundle")
    assert storage.URL_VAR in str(e.value) and storage.CONN_VAR in str(e.value)


def test_empty_values_count_as_unset():
    # .env.example ships WEBAPP_STORAGE_CONNECTION_STRING= blank; a blank must not
    # win over the account URL and then fail inside the SDK.
    s = storage.storage_settings({storage.CONN_VAR: "", storage.URL_VAR: "https://a"})
    assert s == {"connection_string": None, "account_url": "https://a"}


def test_az_cli_dir_goes_on_path_only_when_az_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "orig")
    monkeypatch.setattr(storage.shutil, "which", lambda name: None)
    storage.ensure_az_cli_on_path({storage.AZ_DIR_VAR: str(tmp_path)})
    assert os.environ["PATH"] == str(tmp_path) + os.pathsep + "orig"

    monkeypatch.setenv("PATH", "orig")
    monkeypatch.setattr(storage.shutil, "which", lambda name: "C:/found/az.cmd")
    storage.ensure_az_cli_on_path({storage.AZ_DIR_VAR: str(tmp_path)})
    assert os.environ["PATH"] == "orig"


def test_auth_label_never_prints_the_connection_string():
    label = storage.auth_label({"connection_string": "AccountName=a;AccountKey=SECRET",
                                "account_url": None})
    assert "SECRET" not in label
