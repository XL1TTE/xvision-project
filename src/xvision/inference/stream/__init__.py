"""Video sources for the live pipeline: local files (default) and YouTube (extra)."""
from .videolocal import LocalVideoReader
from .youtube import SABRStreamingBridge, YouTubeStreamReader

__all__ = ["LocalVideoReader", "SABRStreamingBridge", "YouTubeStreamReader"]
