# Packaging (planned for a later stage)

- `linux/build_deb.sh`: builds `splatoon_<version>_amd64.deb` with
  `dpkg-deb` from a staged `/usr/bin` launcher and a Python venv.
- `windows/build_msi.ps1`: builds a Windows installer from a PyInstaller
  bundle.

Both scripts are stubs in Stage 1. They are listed so the layout is fixed
before the release work starts.
