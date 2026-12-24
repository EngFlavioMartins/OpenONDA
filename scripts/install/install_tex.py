"""Install the TeX tools of the tutorial figures inside the active Conda environment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile

PACKAGES = (
    # The package newpx does not name the packages that its style files load; these
    # collections hold them.
    "collection-latexrecommended",
    "collection-latexextra",
    "collection-fontsrecommended",
    "collection-mathscience",
    "collection-plaingeneric",
    # newpx takes font encodings from newtx.
    "newpx",
    "newtx",
    "type1cm",
    "cm-super",
    "dvipng",
)


RELEASE = "https://api.github.com/repos/rstudio/tinytex-releases/releases/latest"


def download(url: str, destination: Path) -> None:
    """Download a file with curl; give up below 1 kB/s for a minute."""
    options = "--fail --location --connect-timeout 20 --speed-limit 1024 --speed-time 60 --retry 3"
    subprocess.run(["curl", *options.split(), "--output", str(destination), url], check=True)


def download_tinytex(tex_root: Path, prefix: Path) -> None:
    """Unpack the latest TinyTeX release into ``tex_root`` after checking its SHA-256."""
    system = "darwin" if platform.system() == "Darwin" else "linux-x86_64"
    with tempfile.TemporaryDirectory(prefix="openonda-tex-", dir=prefix) as directory:
        staging = Path(directory)
        download(RELEASE, staging / "release.json")
        release = json.loads((staging / "release.json").read_text())
        assets = [
            asset
            for asset in release["assets"]
            if asset["name"].startswith(f"TinyTeX-1-{system}-v")
            and asset["name"].endswith(".tar.xz")
        ]
        if len(assets) != 1:
            raise RuntimeError(f"No unique TinyTeX release for {system}")
        archive = staging / "tex.tar.xz"
        download(assets[0]["browser_download_url"], archive)
        with archive.open("rb") as stream:
            digest = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != assets[0].get("digest"):
            raise RuntimeError("TinyTeX download failed its SHA-256 check")
        with tarfile.open(archive) as bundle:
            bundle.extractall(staging / "unpacked", filter="data")
        roots = [item for item in (staging / "unpacked").iterdir() if (item / "bin").is_dir()]
        if len(roots) != 1:
            raise RuntimeError("Unexpected TinyTeX archive layout")
        tex_root.parent.mkdir(parents=True, exist_ok=True)
        roots[0].rename(tex_root)


def link_commands(commands: Path, prefix: Path) -> None:
    """Link the TeX commands into ``bin`` of the environment, so that activation finds them."""
    for executable in commands.iterdir():
        link = prefix / "bin" / executable.name
        target = Path("..") / executable.relative_to(prefix)
        if link.is_symlink() and link.readlink() == target:
            continue
        if link.exists() or link.is_symlink():
            raise RuntimeError(f"Refusing to replace an existing TeX command: {link}")
        link.symlink_to(target)


def install_tex(prefix: Path) -> None:
    """Install TinyTeX and the packages of the tutorial figures inside a Conda environment."""
    if not (prefix / "conda-meta").is_dir():
        raise RuntimeError("Run source install.sh to install the OpenONDA environment.")
    tex_root = prefix / "share" / "openonda-tex"
    if not list(tex_root.glob("bin/*/tlmgr")):
        if tex_root.exists():
            raise RuntimeError(f"Incomplete TeX installation at {tex_root}")
        download_tinytex(tex_root, prefix)
    managers = list(tex_root.glob("bin/*/tlmgr"))
    if len(managers) != 1:
        raise RuntimeError(f"Cannot locate TinyTeX's package manager in {tex_root}")
    manager = managers[0]
    # The record of the installed packages spares a second download, which fails once the TeX
    # Live repository has moved on to the next year.
    package_record = tex_root / ".openonda-packages.json"
    if not package_record.is_file() or json.loads(package_record.read_text()) != list(PACKAGES):
        subprocess.run([str(manager), "update", "--self"], check=True)
        subprocess.run([str(manager), "install", *PACKAGES], check=True)
        package_record.write_text(json.dumps(PACKAGES) + "\n")
    link_commands(manager.parent, prefix)
    print(f"The TeX tools for the figures are installed in {tex_root}.")


if __name__ == "__main__":
    install_tex(Path(sys.prefix))
