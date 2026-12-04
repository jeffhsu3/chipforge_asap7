"""The ``asap7`` command routes to the generators, as ``gt2n`` does."""

from __future__ import annotations

import importlib

import pytest

from chipforge_asap7 import cli


def test_every_generator_has_a_main_that_takes_argv():
    for _, table in cli.GROUPS.values():
        modules = [table] if isinstance(table, str) else [m for m, _ in table.values()]
        for module in modules:
            main = importlib.import_module(module).main
            assert "argv" in main.__code__.co_varnames[: main.__code__.co_argcount]


def test_help_lists_the_groups_and_a_groups_generators(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert all(group in out for group in cli.GROUPS)
    assert cli.main(["rom"]) == 2
    out = capsys.readouterr().out
    assert (
        "usage: asap7 rom "
        "{nor,brom,brom-timing,brom-reduced-timing,brom-liberty,brom-search,"
        "brom-signoff,nor-read,nor-address-search,brom-pex}"
    ) in out
    assert cli.main(["sram"]) == 2
    sram_out = capsys.readouterr().out
    assert (
        "usage: asap7 sram "
        "{6t,6t-bench,6t-characterize,6t-read,column-bench,macro-bench,1r1w,1r1w-characterize}"
        in sram_out
    )


@pytest.mark.parametrize(
    "argv, message",
    [(["nope"], "unknown group 'nope'"), (["rom", "nope"], "unknown generator 'nope'")],
)
def test_unknown_names_are_usage_errors(capsys, argv, message):
    assert cli.main(argv) == 2
    assert message in capsys.readouterr().err


def test_a_generator_gets_the_rest_of_the_line_under_its_own_name(monkeypatch):
    seen = {}

    def fake_main(argv):
        import sys

        seen["argv"], seen["prog"] = argv, sys.argv[0]
        return 3

    monkeypatch.setattr("chipforge_asap7.brom.timing.main", fake_main)
    assert cli.main(["rom", "brom-timing", "--word-bits", "8"]) == 3
    assert seen == {"argv": ["--word-bits", "8"], "prog": "asap7 rom brom-timing"}


@pytest.mark.parametrize(
    "subcmd, module",
    [
        ("6t", "chipforge_asap7.sram6t.views"),
        ("1r1w", "chipforge_asap7.sram1r1w.views"),
    ],
)
def test_sram_views_characterize_cli_wiring(monkeypatch, tmp_path, subcmd, module):
    seen: dict[str, object] = {}

    def fake_write_views(
        spec,
        out,
        cells=None,
        timing_report=None,
        *,
        characterize=False,
        corners=("tt", "ff", "ss"),
        wire_model=None,
        characterize_jobs=4,
    ):
        seen.update(
            {
                "name": spec.name,
                "out": out,
                "timing_report": timing_report,
                "characterize": characterize,
                "corners": list(corners),
                "wire_model": wire_model,
                "characterize_jobs": characterize_jobs,
            }
        )
        return {}

    monkeypatch.setattr(f"{module}.write_views", fake_write_views)
    wl = "8" if subcmd == "6t" else "16"
    rc = cli.main(
        [
            "sram",
            subcmd,
            "--wordlines",
            wl,
            "--bits",
            "8",
            "--output-dir",
            str(tmp_path),
            "--characterize",
            "--corners",
            "tt",
            "--wire-model",
            "bench",
            "--characterize-jobs",
            "2",
        ]
    )
    assert rc == 0
    assert seen == {
        "name": "sram6t_64x8" if subcmd == "6t" else "sram1r1w_64x8",
        "out": tmp_path,
        "timing_report": None,
        "characterize": True,
        "corners": ["tt"],
        "wire_model": "bench",
        "characterize_jobs": 2,
    }

    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "sram",
                subcmd,
                "--characterize",
                "--timing",
                str(tmp_path / "timing.json"),
            ]
        )
    assert exc.value.code == 2
