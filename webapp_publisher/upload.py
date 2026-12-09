"""Serialize bundle files and upload them to Blob storage.

`upload_fn` is injectable so tests never need real Azure credentials or
network access. When not supplied, a real Azure Blob uploader is built for
`container` from `connection_string` or, without one, `account_url` plus the
caller's Entra identity (see storage.py).
"""
import json
from webapp_publisher.build_bundle import to_native
from webapp_publisher.storage import container_client


def _default_upload_fn(container, *, connection_string=None, account_url=None):
    from azure.storage.blob import ContentSettings
    cont = container_client(container, connection_string=connection_string,
                            account_url=account_url)

    def upload(name, text):
        cont.upload_blob(
            name=name, data=text.encode("utf-8"), overwrite=True,
            content_settings=ContentSettings(content_type="application/json", cache_control="no-cache"),
        )
    return upload


MANIFEST = "manifest.json"


def upload_bundle(bundle, *, container, connection_string=None, account_url=None,
                  upload_fn=None):
    """Upload every bundle file, with manifest.json LAST.

    The manifest is the commit point: it carries the pitcher index the app routes
    on, so publishing it before the blobs it references means a failure partway
    leaves the live app pointed at files that are missing or stale. Uploading it
    last keeps the last good data live until the new data is fully in place.
    """
    upload_fn = upload_fn or _default_upload_fn(
        container, connection_string=connection_string, account_url=account_url)
    names = [n for n in bundle if n != MANIFEST] + [n for n in bundle if n == MANIFEST]
    uploaded = []
    for name in names:
        text = json.dumps(to_native(bundle[name]), allow_nan=False, separators=(",", ":"))
        upload_fn(name, text)
        uploaded.append(name)
    return uploaded
