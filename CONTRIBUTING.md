# Developing Kotva

Kotva lives in `afermg/kotva`. Run commands from its repository root:

```bash
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest tests -q
python -m build --outdir dist
python -m twine check --strict dist/*
```

Use `ruff check --fix .` and `ruff format .` to apply fixes. Ruff is pinned
identically in the development extra and `.pre-commit-config.yaml`. If you use
prek, run `prek run --all-files`. No Nix setup or JUMP Hub checkout is required.

`.github/workflows/ci.yml` checks lint and formatting, tests Python 3.10,
3.12, 3.13, and 3.14, and tests the minimum dependency versions on Python 3.10.
It also builds an sdist and a wheel from that sdist, validates their metadata,
and tests the installed wheel.

The two optional prototype-parity tests run only when `KOTVA_PROTOTYPE_DIR` is
set to the `workspace/analysis/jump_reference_mapping` directory of a JUMP Hub
research checkout. They skip otherwise; the remaining tests are self-contained.
Setting the variable to an invalid location fails rather than silently skipping.

## One-time trusted-publishing setup

Use these identifiers consistently:

| Setting | Value |
| --- | --- |
| PyPI project, import, and CLI | `kotva` |
| GitHub owner | `afermg` |
| GitHub repository | `kotva` |
| Release workflow filename | `release.yml` |
| GitHub environment | `pypi` |
| Release tag | `v` followed by the package version, e.g. `v0.1.0` |

1. In GitHub, create the `pypi` environment with a required maintainer reviewer
   and deployments restricted to `v*` tags. With a sole maintainer, self-review
   must remain allowed so that maintainer can approve their release. For a team,
   require a different reviewer where available.
2. In the intended maintainer's PyPI account, add a **pending trusted publisher**
   for the new `kotva` project using the owner, repository, workflow filename,
   and environment above. Use an ordinary trusted publisher once the project
   exists. Do not use the old JUMP Hub configuration.

A pending publisher does not reserve the package name. The first successful
publication creates the PyPI project and converts it to an ordinary publisher.
Do not publish an empty placeholder solely to reserve the name.

No `PYPI_API_TOKEN` secret is needed. Only the isolated publishing job receives
`id-token: write`; it downloads the tested distributions without checking out or
executing project source. Pull requests and ordinary pushes cannot publish.

See the official [PyPI new-project trusted-publishing guide](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
and the [PyPA publishing action](https://github.com/pypa/gh-action-pypi-publish).

## Releasing

1. Update `project.version` in `pyproject.toml` and `__version__` in
   `src/kotva/__init__.py` together, and review the scientific limitations.
2. Merge reviewed changes and checks into the release commit.
3. Tag that commit `v0.1.0` (substituting the intended version), then publish
   its GitHub Release in `afermg/kotva`.
4. The release workflow verifies the tag against package metadata and reruns
   all checks before requesting approval for the `pypi` environment.
5. Approve only after reviewing the commit and artifacts. The publishing job
   sends the exact checked wheel and sdist to PyPI using OIDC trusted publishing.

Uploading a version is not an editable operation; use a new version for fixes.
