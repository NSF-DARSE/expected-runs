"""How the publisher signs in to Blob storage.

Two ways, checked in this order:

1. WEBAPP_STORAGE_CONNECTION_STRING, if set. Carries the account key. Kept only
   so a local Azurite run or an old .env still works; the production account
   is having key access turned off, after which a key-based string is refused.
2. WEBAPP_STORAGE_ACCOUNT_URL (https://<account>.blob.core.windows.net) with
   DefaultAzureCredential. On Jack's machine that resolves to his `az login`,
   so whoever runs the publisher needs Storage Blob Data Contributor on the
   account (Reader is enough for the read-only checks).

AzureCliCredential finds az with shutil.which. On this machine the CLI is a
venv shim that is not on PATH, so without help every identity run fails with
"Azure CLI not found" and reads like a missing install. AZ_CLI_DIR names the
folder holding az.bat / az.cmd; it is put on this process's PATH only when az
is not already findable.
"""
from __future__ import annotations

import os
import shutil

CONN_VAR = "WEBAPP_STORAGE_CONNECTION_STRING"
URL_VAR = "WEBAPP_STORAGE_ACCOUNT_URL"
AZ_DIR_VAR = "AZ_CLI_DIR"


def storage_settings(environ=None) -> dict:
    """The two sign-in settings from the environment. Either may be None."""
    env = os.environ if environ is None else environ
    return {
        "connection_string": env.get(CONN_VAR) or None,
        "account_url": env.get(URL_VAR) or None,
    }


def require_storage(settings: dict, purpose: str) -> None:
    """Fail before any work is done if there is no way to reach storage."""
    if not settings.get("connection_string") and not settings.get("account_url"):
        raise ValueError(
            f"{purpose} needs storage: set {URL_VAR} (signs in with az login / managed "
            f"identity) or {CONN_VAR}.")


def ensure_az_cli_on_path(environ=None) -> None:
    """Put AZ_CLI_DIR on PATH when az is not already findable. No-op otherwise."""
    env = os.environ if environ is None else environ
    if shutil.which("az"):
        return
    az_dir = env.get(AZ_DIR_VAR)
    if az_dir and os.path.isdir(az_dir):
        os.environ["PATH"] = az_dir + os.pathsep + os.environ.get("PATH", "")


def auth_label(settings: dict) -> str:
    """Which sign-in a run will use, for the log. Never includes a secret."""
    if settings.get("connection_string"):
        return CONN_VAR
    return f"Entra ID (DefaultAzureCredential) against {settings.get('account_url')}"


def container_client(container: str, *, connection_string: str | None = None,
                     account_url: str | None = None):
    """A ContainerClient for `container`, by connection string or by identity."""
    from azure.storage.blob import ContainerClient  # lazy: tests never need Azure

    if connection_string:
        return ContainerClient.from_connection_string(connection_string, container)
    if not account_url:
        raise ValueError(f"no storage configured: set {URL_VAR} or {CONN_VAR}")
    ensure_az_cli_on_path()
    from azure.identity import DefaultAzureCredential
    return ContainerClient(account_url, container, credential=DefaultAzureCredential())
