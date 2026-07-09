"""Subsonic API client for fetching playlists and streaming audio."""

import hashlib
import os
import secrets
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()


class SubsonicClient:
    """Client for Subsonic/Navidrome API."""

    def __init__(self):
        self.base_url = os.getenv("SUBSONIC_URL", "").rstrip("/")
        self.username = os.getenv("SUBSONIC_USER", "")
        self.password = os.getenv("SUBSONIC_PASS", "")
        self.api_version = "1.16.1"
        self.client_name = "songclassifier"

        if not all([self.base_url, self.username, self.password]):
            raise ValueError("Missing SUBSONIC_URL, SUBSONIC_USER, or SUBSONIC_PASS in .env")

    def _auth_params(self) -> dict:
        """Generate authentication parameters with salt+token."""
        salt = secrets.token_hex(8)
        token = hashlib.md5((self.password + salt).encode()).hexdigest()
        return {
            "u": self.username,
            "t": token,
            "s": salt,
            "v": self.api_version,
            "c": self.client_name,
            "f": "json",
        }

    def _request(self, endpoint: str, **params) -> dict:
        """Make authenticated request to Subsonic API."""
        url = f"{self.base_url}/rest/{endpoint}"
        all_params = {**self._auth_params(), **params}
        response = requests.get(url, params=all_params, timeout=30)
        response.raise_for_status()
        data = response.json()

        # Check for Subsonic API errors
        subsonic_response = data.get("subsonic-response", {})
        if subsonic_response.get("status") != "ok":
            error = subsonic_response.get("error", {})
            raise RuntimeError(f"Subsonic API error: {error.get('message', 'Unknown error')}")

        return subsonic_response

    def get_playlists(self) -> list[dict]:
        """Get all playlists."""
        response = self._request("getPlaylists")
        playlists = response.get("playlists", {}).get("playlist", [])
        return playlists if isinstance(playlists, list) else [playlists]

    def get_playlist(self, playlist_id: str) -> dict:
        """Get playlist details including songs."""
        response = self._request("getPlaylist", id=playlist_id)
        return response.get("playlist", {})

    def get_playlist_songs(self, playlist_id: str, limit: int | None = None) -> list[dict]:
        """Get songs from a playlist, optionally limited."""
        playlist = self.get_playlist(playlist_id)
        songs = playlist.get("entry", [])
        if not isinstance(songs, list):
            songs = [songs] if songs else []
        if limit:
            songs = songs[:limit]
        return songs

    def stream_url(self, song_id: str) -> str:
        """Get streaming URL for a song (for direct download)."""
        params = self._auth_params()
        params["id"] = song_id
        query = "&".join(f"{k}={v}" for k, v in params.items())
        return f"{self.base_url}/rest/stream?{query}"

    def download_song(self, song_id: str, output_dir: Path, filename: str | None = None) -> Path:
        """Download a song to disk."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        url = f"{self.base_url}/rest/stream"
        params = {**self._auth_params(), "id": song_id}

        response = requests.get(url, params=params, stream=True, timeout=120)
        response.raise_for_status()

        # Determine filename from content-disposition or use song_id
        if filename is None:
            content_disp = response.headers.get("content-disposition", "")
            if "filename=" in content_disp:
                filename = content_disp.split("filename=")[-1].strip('"\'')
            else:
                # Try to get extension from content-type
                content_type = response.headers.get("content-type", "audio/mpeg")
                ext = ".mp3" if "mpeg" in content_type else ".flac" if "flac" in content_type else ".mp3"
                filename = f"{song_id}{ext}"

        output_path = output_dir / filename
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        return output_path


def list_playlists():
    """Print all available playlists."""
    client = SubsonicClient()
    playlists = client.get_playlists()
    print(f"Found {len(playlists)} playlists:\n")
    for p in playlists:
        print(f"  {p.get('id'):30} | {p.get('name'):40} | {p.get('songCount', 0)} songs")


if __name__ == "__main__":
    list_playlists()
