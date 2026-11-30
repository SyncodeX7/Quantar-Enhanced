# Native Linux packages for quantar-enhanced

The Python package `quantar-enhanced` is published on PyPI. These files provide
native Linux packaging for distributions. Note that adding a package to a
distribution's **official** repositories (so plain `pacman -S`, `apt`, or `dnf`
finds it) requires being accepted as a package maintainer for that
distribution; anyone can install the artifacts below, and Arch users can use the
AUR.

## Arch / CachyOS / Manjaro (`pacman`)

`packaging/arch/PKGBUILD` builds `python-quantar-enhanced` from the PyPI source
release. Build and install:

```bash
cp packaging/arch/PKGBUILD /tmp/qe-pkg/
cd /tmp/qe-pkg
makepkg -f
sudo pacman -U python-quantar-enhanced-2.0.0-1-x86_64.pkg.tar.zst
```

Run `pacman -S python-quantar-enhanced` once `python-quantar-enhanced` is in a
synced repo you have added.

### Local pacman repository (any host)

```bash
mkdir -p repo
cp python-quantar-enhanced-2.0.0-1-*.pkg.tar.zst repo/
repo-add repo/quantar-enhanced.db.tar.zst repo/*.pkg.tar.zst
# serve `repo/` over HTTP(S), then on each machine add to /etc/pacman.conf:
#
#   [quantar-enhanced]
#   SigLevel = Optional TrustAll
#   Server = https://example.com/repo
#
sudo pacman -Syu python-quantar-enhanced
```

### AUR

Publish `packaging/arch/PKGBUILD` as `python-quantar-enhanced` on the
[Arch User Repository](https://aur.archlinux.org); Arch users then run
`yay -S python-quantar-enhanced` or `paru -S python-quantar-enhanced`.

## Debian / Ubuntu (`apt`)

`packaging/debian/` contains a `debhelper` skeleton. Build and install:

```bash
cp -r packaging/debian /path/to/Quantar-Enhanced/debian
sudo apt-get install -y devscripts debhelper python3-pip cargo rustc python3-numpy
dpkg-buildpackage -us -uc -b
sudo apt install ./../python3-quantar-enhanced_2.0.0-1_*.deb
```

or `sudo dpkg -i python3-quantar-enhanced_*.deb`. Submitting to Debian/Ubuntu
repositories requires a maintainer / sponsor.

## Fedora / RHEL / openSUSE (`dnf`, `zypper`)

`packaging/rpm/quantar-enhanced.spec` builds `python3-quantar-enhanced`:

```bash
spectool -g -R packaging/rpm/quantar-enhanced.spec
rpmbuild -ba packaging/rpm/quantar-enhanced.spec
sudo dnf install rpmbuild/RPMS/*/*quantar-enhanced*.rpm
```

## Already packaged alternatives

* `pip install quantar-enhanced`
* `uv pip install quantar-enhanced`
* Arch has `python-*` convention; `quantar-enhanced` on PyPI is `python-quantar-enhanced` in PKGBUILD.
