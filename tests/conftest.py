"""Shared fixtures. Generates a small, deterministic sample clip with ffmpeg so
the perception and render tests exercise the real toolchain (no binary fixtures
checked into the tree)."""

import shutil
import subprocess

import pytest

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


@pytest.fixture(scope="session")
def sample_clip(tmp_path_factory):
    """A 6s 320x240 clip: 440Hz tone with a deliberate silence between 2s and 4s."""

    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("media") / "sample.mp4"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30:duration=6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=6",
        "-filter_complex",
        "[1:a]volume=0:enable='between(t,2,4)'[a]",
        "-map",
        "0:v",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return str(out)


@pytest.fixture(scope="session")
def two_clips(tmp_path_factory):
    """Two distinct 3s 320x240 clips (different content/tone) for transition tests."""

    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    d = tmp_path_factory.mktemp("media2")
    specs = [
        ("a.mp4", "testsrc2=size=320x240:rate=30:duration=3", "sine=frequency=440:duration=3"),
        ("b.mp4", "smptebars=size=320x240:rate=30:duration=3", "sine=frequency=660:duration=3"),
    ]
    paths = []
    for name, vsrc, asrc in specs:
        out = d / name
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostdin", "-y",
                "-f", "lavfi", "-i", vsrc,
                "-f", "lavfi", "-i", asrc,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                str(out),
            ],
            check=True,
            capture_output=True,
        )
        paths.append(str(out))
    return paths


@pytest.fixture(scope="session")
def silent_audio_clip(tmp_path_factory):
    """A 4s clip whose audio track is entirely silent (anullsrc)."""

    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("sa") / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=4",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
            "-map", "0:v", "-map", "1:a", "-t", "4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out),
        ],
        check=True,
        capture_output=True,
    )
    return str(out)


@pytest.fixture(scope="session")
def video_only_clip(tmp_path_factory):
    """A 4s 320x240 clip with NO audio track (b-roll / silent footage)."""

    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("vo") / "vo.mp4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
        ],
        check=True,
        capture_output=True,
    )
    return str(out)


@pytest.fixture(scope="session")
def three_clips(tmp_path_factory):
    """Three distinct 3s 320x240 clips for chained-transition tests."""

    if not HAS_FFMPEG:
        pytest.skip("ffmpeg not installed")
    d = tmp_path_factory.mktemp("media3")
    specs = [
        ("a.mp4", "testsrc2=size=320x240:rate=30:duration=3", "sine=frequency=440:duration=3"),
        ("b.mp4", "smptebars=size=320x240:rate=30:duration=3", "sine=frequency=660:duration=3"),
        ("c.mp4", "testsrc=size=320x240:rate=30:duration=3", "sine=frequency=880:duration=3"),
    ]
    paths = []
    for name, vsrc, asrc in specs:
        out = d / name
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostdin", "-y",
                "-f", "lavfi", "-i", vsrc,
                "-f", "lavfi", "-i", asrc,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                str(out),
            ],
            check=True,
            capture_output=True,
        )
        paths.append(str(out))
    return paths
