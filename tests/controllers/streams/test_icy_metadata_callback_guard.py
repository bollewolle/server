"""Tests for ICY metadata parsing when a provider owns stream_metadata via callback."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from music_assistant_models.enums import ContentType, MediaType, StreamType
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.constants import STREAMDETAILS_INBAND_TITLE_KEY
from music_assistant.controllers.streams.audio import StreamsAudio

_META = b"StreamTitle='Some Artist - Some Song';"


def _stream_details(with_callback: bool) -> StreamDetails:
    """Return radio StreamDetails, optionally with a provider metadata callback."""
    return StreamDetails(
        item_id="radio1",
        provider="test",
        audio_format=AudioFormat(content_type=ContentType.MP3, channels=2),
        media_type=MediaType.RADIO,
        stream_type=StreamType.ICY,
        path="http://example.invalid/stream",
        duration=0,
        stream_metadata_update_callback=AsyncMock() if with_callback else None,
    )


def test_provider_callback_owns_stream_metadata() -> None:
    """With a provider callback, ICY parsing records the in-band title and nothing else."""
    audio = StreamsAudio(MagicMock())
    sd = _stream_details(with_callback=True)

    audio._parse_icy_metadata(_META, sd)

    assert sd.data is not None
    assert sd.data[STREAMDETAILS_INBAND_TITLE_KEY] == "Some Artist - Some Song"
    assert sd.stream_metadata is None
    assert sd.stream_title is None


def test_without_callback_icy_builds_stream_metadata() -> None:
    """Without a provider callback, ICY parsing keeps building stream_metadata itself."""
    mass = MagicMock()
    mass.metadata.normalize_radio_artist_name.side_effect = lambda artist: artist
    mass.metadata.get_radio_stream_station_image.return_value = None
    audio = StreamsAudio(mass)
    sd = _stream_details(with_callback=False)

    audio._parse_icy_metadata(_META, sd)

    assert sd.stream_metadata is not None
    assert sd.stream_metadata.title == "Some Song"
    assert sd.stream_metadata.artist == "Some Artist"
    assert sd.stream_title == "Some Artist - Some Song"
