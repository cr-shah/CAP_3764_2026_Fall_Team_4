"""Credential-free, synthetic archive checks, including failure preservation."""

import hashlib
import stat
import zipfile

import pytest

from src import acquire_data as acquisition


def archive_at(tmp_path, entries):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, content in entries:
            bundle.writestr(name, content)
    return archive


@pytest.mark.parametrize("content", [b"a,b\n1,2\n", b"a,b\r\n1,2\r\n"])
def test_verified_import_normalizes_copy_only(tmp_path, monkeypatch, content):
    canonical = b"a,b\n1,2\n"
    monkeypatch.setattr(acquisition, "EXPECTED_SHA256", hashlib.sha256(canonical).hexdigest())
    archive = archive_at(tmp_path, [(acquisition.RAW_FILENAME, content), ("ignored.txt", b"x")])
    before = archive.read_bytes()
    destination = tmp_path / "raw.csv"
    destination.write_bytes(b"previous")
    result = acquisition.import_archive(archive, destination)
    assert destination.read_bytes() == canonical
    assert archive.read_bytes() == before
    assert result["normalized_crlf"] == (content != canonical)
    assert not (tmp_path / "ignored.txt").exists()
    assert not list(tmp_path.glob(".dataco-*"))


@pytest.mark.parametrize("entries", [
    [(acquisition.RAW_FILENAME, b"changed")],
    [("../" + acquisition.RAW_FILENAME, b"x")],
    [("/" + acquisition.RAW_FILENAME, b"x")],
    [("folder\\" + acquisition.RAW_FILENAME, b"x")],
    [("wrong.csv", b"x")],
    [(acquisition.RAW_FILENAME, b"x"), ("nested/" + acquisition.RAW_FILENAME, b"x")],
])
def test_rejects_bad_input_without_replacing_existing_data(tmp_path, entries):
    archive = archive_at(tmp_path, entries)
    destination = tmp_path / "raw.csv"
    destination.write_bytes(b"good existing data")
    with pytest.raises(ValueError):
        acquisition.import_archive(archive, destination)
    assert destination.read_bytes() == b"good existing data"
    assert not list(tmp_path.glob(".dataco-*"))


def test_rejects_oversize_and_symlinks(tmp_path, monkeypatch):
    archive = archive_at(tmp_path, [(acquisition.RAW_FILENAME, b"large")])
    monkeypatch.setattr(acquisition, "MAX_BYTES", 2)
    with pytest.raises(ValueError, match="size limit"):
        acquisition.import_archive(archive, tmp_path / "raw.csv")
    info = zipfile.ZipInfo(acquisition.RAW_FILENAME)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    archive = archive_at(tmp_path, [(info, b"target")])
    with pytest.raises(ValueError, match="unsafe"):
        acquisition.import_archive(archive, tmp_path / "raw.csv")


def test_crlf_across_chunk_boundary(tmp_path, monkeypatch):
    canonical = b"a" * (1024 * 1024 - 1) + b"\nend\r"
    monkeypatch.setattr(acquisition, "EXPECTED_SHA256", hashlib.sha256(canonical).hexdigest())
    archive = archive_at(tmp_path, [(acquisition.RAW_FILENAME, canonical.replace(b"\n", b"\r\n"))])
    destination = tmp_path / "raw.csv"
    acquisition.import_archive(archive, destination)
    assert destination.read_bytes() == canonical


def test_corrupt_zip_and_destination_symlink_preserve_data(tmp_path):
    source = tmp_path / "bad.zip"
    source.write_bytes(b"not a ZIP")
    destination = tmp_path / "raw.csv"
    destination.write_bytes(b"good")
    with pytest.raises(zipfile.BadZipFile):
        acquisition.import_archive(source, destination)
    alias = tmp_path / "link.csv"
    alias.symlink_to(destination)
    with pytest.raises(ValueError, match="symbolic"):
        acquisition.import_archive(source, alias)
    assert destination.read_bytes() == b"good"


def test_crc_failure_cleans_staging_and_preserves_existing_data(tmp_path):
    archive = archive_at(tmp_path, [(acquisition.RAW_FILENAME, b"unique synthetic content")])
    archive.write_bytes(archive.read_bytes().replace(b"unique synthetic content", b"broken synthetic content"))
    destination = tmp_path / "raw.csv"
    destination.write_bytes(b"good")
    with pytest.raises(zipfile.BadZipFile):
        acquisition.import_archive(archive, destination)
    assert destination.read_bytes() == b"good"
    assert not list(tmp_path.glob(".dataco-*"))


def test_cli_reports_failure_without_traceback(tmp_path, monkeypatch, capsys):
    archive = archive_at(tmp_path, [(acquisition.RAW_FILENAME, b"changed")])
    destination = tmp_path / "raw.csv"
    destination.write_bytes(b"good")
    monkeypatch.setattr("sys.argv", ["acquire_data", "--archive", str(archive),
                                    "--destination", str(destination)])
    with pytest.raises(SystemExit) as error:
        acquisition.main()
    assert error.value.code == 1
    assert "checksum mismatch" in capsys.readouterr().err
    assert destination.read_bytes() == b"good"
