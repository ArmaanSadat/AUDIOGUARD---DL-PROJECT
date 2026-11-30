"""Download a public GitHub Release checkpoint safely at service startup."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, build_opener

MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024
_ALLOWED_REDIRECT_SUFFIX = ".githubusercontent.com"


class CheckpointDownloadError(ValueError):
    """A configured checkpoint URL could not be downloaded safely."""


def _is_allowed_github_host(parsed) -> bool:
    hostname = parsed.hostname or ""
    try:
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and port in (None, 443)
        and parsed.username is None
        and parsed.password is None
        and (hostname == "github.com" or hostname.endswith(_ALLOWED_REDIRECT_SUFFIX))
    )


def _is_github_asset_url(url: str) -> bool:
    parsed = urlparse(url)
    return (
        _is_allowed_github_host(parsed)
        and parsed.hostname == "github.com"
        and len(parsed.path.strip("/").split("/")) >= 6
        and "/releases/download/" in parsed.path
    )


class _GitHubReleaseRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, new_url):
        parsed = urlparse(new_url)
        if not _is_allowed_github_host(parsed):
            raise CheckpointDownloadError("checkpoint URL redirected outside GitHub")
        return super().redirect_request(req, fp, code, msg, headers, new_url)


def download_checkpoint(url: str, destination: str | Path) -> Path:
    """Download a public GitHub release asset to a bounded, atomically replaced file."""
    if not _is_github_asset_url(url):
        raise CheckpointDownloadError(
            "AUDIOGUARD_CKPT_URL must be an HTTPS GitHub Releases download URL"
        )

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    opener = build_opener(_GitHubReleaseRedirectHandler())
    try:
        with opener.open(url, timeout=60) as response:
            final_url = urlparse(response.geturl())
            if not _is_allowed_github_host(final_url):
                raise CheckpointDownloadError("checkpoint URL redirected outside GitHub")
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_CHECKPOINT_BYTES:
                raise CheckpointDownloadError("checkpoint exceeds the 512 MiB download limit")

            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=".checkpoint-", delete=False
            ) as output:
                temporary_path = Path(output.name)
                total = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_CHECKPOINT_BYTES:
                        raise CheckpointDownloadError(
                            "checkpoint exceeds the 512 MiB download limit"
                        )
                    output.write(chunk)
                if total == 0:
                    raise CheckpointDownloadError("GitHub checkpoint asset is empty")
        os.replace(temporary_path, destination)
    except CheckpointDownloadError:
        raise
    except HTTPError as exc:
        raise CheckpointDownloadError(
            f"GitHub checkpoint download returned HTTP {exc.code}"
        ) from exc
    except Exception as exc:
        raise CheckpointDownloadError("GitHub checkpoint download failed") from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination
