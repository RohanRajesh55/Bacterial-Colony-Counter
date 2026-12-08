"""Validate portable skill bundle (skills/*/SKILL.md) and MCP registry metadata."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback without extra deps
    tomllib = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parent.parent
KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def validate_skill_bundle(skill_dir: Path) -> list[str]:
    errors: list[str] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return [f"Missing SKILL.md in {skill_dir}"]

    content = skill_md.read_text(encoding="utf-8")
    if not content.startswith("---\n"):
        return [f"{skill_md}: missing YAML frontmatter opening '---'"]

    parts = content.split("\n---\n", 1)
    if len(parts) != 2:
        return [f"{skill_md}: missing YAML frontmatter closing '---'"]

    raw_frontmatter, body = parts[0][4:], parts[1].strip()
    try:
        meta = yaml.safe_load(raw_frontmatter)
    except yaml.YAMLError as exc:
        return [f"{skill_md}: invalid YAML frontmatter: {exc}"]

    if not isinstance(meta, dict):
        return [f"{skill_md}: frontmatter must be a mapping"]

    name = meta.get("name")
    desc = meta.get("description")
    if not isinstance(name, str) or not KEBAB_RE.match(name):
        errors.append(f"{skill_md}: 'name' must be lowercase kebab-case, got {name!r}")
    elif name != skill_dir.name:
        errors.append(
            f"{skill_md}: 'name' ({name!r}) must match directory name ({skill_dir.name!r})"
        )

    if not isinstance(desc, str) or not desc.strip():
        errors.append(f"{skill_md}: missing non-empty 'description'")
    elif len(desc.strip()) > 1024:
        errors.append(f"{skill_md}: 'description' exceeds 1024 chars ({len(desc.strip())})")

    if not body or len(body) < 100:
        errors.append(f"{skill_md}: body documentation is unexpectedly short")

    return errors


def _read_project_meta(pyproject_path: Path) -> tuple[str, str]:
    text = pyproject_path.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(text)
        return str(data["project"]["name"]), str(data["project"]["version"])
    name_m = re.search(r'(?m)^name\s*=\s*"([^"]+)"', text)
    ver_m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    if not name_m or not ver_m:
        raise ValueError("Unable to parse project name/version from pyproject.toml")
    return name_m.group(1), ver_m.group(1)


def validate_mcp_metadata(repo_root: Path) -> list[str]:
    errors: list[str] = []
    pkg_name, pkg_version = _read_project_meta(repo_root / "pyproject.toml")

    server_path = repo_root / "server.json"
    if not server_path.is_file():
        return ["Missing server.json at repository root"]

    server = json.loads(server_path.read_text(encoding="utf-8"))
    for req_key in ("$schema", "name", "description", "version", "packages"):
        if req_key not in server:
            errors.append(f"server.json missing required key: {req_key}")

    desc = server.get("description", "")
    if not desc or len(desc) > 100:
        errors.append(f"server.json description must be 1..100 chars, got {len(desc)}")

    if server.get("version") != pkg_version:
        errors.append(
            f"server.json version ({server.get('version')}) != pyproject version ({pkg_version})"
        )

    packages = server.get("packages", [])
    if not packages or packages[0].get("identifier") != pkg_name:
        errors.append(f"server.json packages[0].identifier must match '{pkg_name}'")

    glama_path = repo_root / "glama.json"
    if glama_path.is_file():
        glama = json.loads(glama_path.read_text(encoding="utf-8"))
        if not glama.get("maintainers"):
            errors.append("glama.json must list at least one maintainer")

    return errors


def main() -> int:
    skills_root = REPO_ROOT / "skills"
    if not skills_root.is_dir():
        print("Error: skills/ directory not found", file=sys.stderr)
        return 1

    skill_dirs = sorted(p for p in skills_root.iterdir() if p.is_dir())
    if not skill_dirs:
        print("Error: no skill bundles found under skills/", file=sys.stderr)
        return 1

    all_errors: list[str] = []
    for skill_dir in skill_dirs:
        all_errors.extend(validate_skill_bundle(skill_dir))

    all_errors.extend(validate_mcp_metadata(REPO_ROOT))

    if all_errors:
        for err in all_errors:
            print(f"VALIDATION ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"Validated {len(skill_dirs)} skill bundle(s) and MCP metadata successfully."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
