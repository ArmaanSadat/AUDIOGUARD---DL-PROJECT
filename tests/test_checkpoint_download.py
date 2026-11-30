from urllib.request import Request

import pytest

from backend.checkpoint_download import (
    CheckpointDownloadError,
    _GitHubReleaseRedirectHandler,
    _is_github_asset_url,
    download_checkpoint,
)


def test_accepts_public_github_release_download_url():
    assert _is_github_asset_url(
        "https://github.com/ArmaanSadat/AUDIOGUARD---DL-PROJECT/"
        "releases/download/model-v1/audioguard_best.pt"
    )


@pytest.mark.parametrize("url", [
    "http://github.com/example/project/releases/download/v1/best.pt",
    "https://example.com/example/project/releases/download/v1/best.pt",
    "https://github.com/example/project/archive/refs/heads/main.zip",
])
def test_rejects_non_release_checkpoint_url(url, tmp_path):
    with pytest.raises(CheckpointDownloadError):
        download_checkpoint(url, tmp_path / "best.pt")


def test_release_redirect_rejects_non_github_host():
    handler = _GitHubReleaseRedirectHandler()
    request = Request(
        "https://github.com/example/project/releases/download/v1/best.pt"
    )
    with pytest.raises(CheckpointDownloadError, match="outside GitHub"):
        handler.redirect_request(
            request, None, 302, "Found", {}, "https://example.com/best.pt"
        )
