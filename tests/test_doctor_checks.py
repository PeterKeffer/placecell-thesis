"""Tests for pc doctor Python range and non-mutating write-access checks."""

from __future__ import annotations

from pathlib import Path

from placecell_research.launch.commands import doctor


def test_check_python_enforces_upper_and_lower_bounds(monkeypatch, capsys) -> None:
    monkeypatch.setattr(doctor.platform, "python_version", lambda: "3.13.0")
    monkeypatch.setattr(doctor.sys, "version_info", (3, 13, 0, "final", 0))
    report = doctor._Report()
    doctor._check_python(report)
    out = capsys.readouterr().out
    assert report.failures == 1
    assert "FAIL  python" in out and ">=3.11,<3.13" in out

    monkeypatch.setattr(doctor.platform, "python_version", lambda: "3.10.14")
    monkeypatch.setattr(doctor.sys, "version_info", (3, 10, 14, "final", 0))
    low_report = doctor._Report()
    doctor._check_python(low_report)
    low_out = capsys.readouterr().out
    assert low_report.failures == 1
    assert "FAIL  python" in low_out and ">=3.11,<3.13" in low_out

    monkeypatch.setattr(doctor.platform, "python_version", lambda: "3.12.4")
    monkeypatch.setattr(doctor.sys, "version_info", (3, 12, 4, "final", 0))
    ok_report = doctor._Report()
    doctor._check_python(ok_report)
    ok_out = capsys.readouterr().out
    assert ok_report.failures == 0
    assert "OK    python" in ok_out


def test_check_write_access_does_not_create_missing_output_dirs(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    (tmp_path / "src" / "placecell_research").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    report = doctor._Report()
    doctor._check_write_access(report)
    out = capsys.readouterr().out
    assert report.failures == 0
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "runs").exists()
    assert "will be created on first run" in out


def test_check_write_access_fails_when_output_path_is_a_file(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    (tmp_path / "src" / "placecell_research").mkdir(parents=True)
    (tmp_path / "artifacts").write_text("not a directory")
    monkeypatch.chdir(tmp_path)
    report = doctor._Report()
    doctor._check_write_access(report)
    out = capsys.readouterr().out
    assert report.failures == 1
    assert "FAIL  artifacts" in out


def test_check_write_access_fails_when_output_path_is_a_dangling_symlink(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    (tmp_path / "src" / "placecell_research").mkdir(parents=True)
    (tmp_path / "artifacts").symlink_to(tmp_path / "missing_target")
    monkeypatch.chdir(tmp_path)
    report = doctor._Report()
    doctor._check_write_access(report)
    out = capsys.readouterr().out
    assert report.failures == 1
    assert "FAIL  artifacts" in out and "broken symlink" in out
