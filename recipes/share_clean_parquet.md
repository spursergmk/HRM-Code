# Share the Clean Parquet Shards

## Scope

Package only `02_clean/hrm_code_100m_v1` for private transfer to a project
teammate. The archive must not be committed to GitHub. All 97,976 rows currently
carry `license=unknown`, so this package is an internal research artifact and
must not be publicly redistributed or presented as a release-ready dataset.

## Server commands

```bash
set -euo pipefail

source_dir=/root/autodl-tmp/hrm-code-data/02_clean/hrm_code_100m_v1
share_dir=/root/autodl-tmp/hrm-code-data/00_share
archive="$share_dir/hrm_code_100m_v1_02_clean.zip"

test -d "$source_dir"
mkdir -p "$share_dir"
cd "$(dirname "$source_dir")"

zip -0 -r "$archive" "$(basename "$source_dir")"
unzip -t "$archive"
cd "$share_dir"
sha256sum "$(basename "$archive")" | tee "$(basename "$archive").sha256"
ls -lh "$archive" "$archive.sha256"
```

`-0` stores already-compressed Parquet without wasting time recompressing it.
Upload both the ZIP and `.sha256` file to the team's private cloud folder.

## Recipient verification

```bash
sha256sum -c hrm_code_100m_v1_02_clean.zip.sha256
unzip -t hrm_code_100m_v1_02_clean.zip
unzip hrm_code_100m_v1_02_clean.zip
```

If the recipient uses macOS and `sha256sum` is unavailable, run:

```bash
shasum -a 256 hrm_code_100m_v1_02_clean.zip
```

and compare the printed digest with the `.sha256` file manually.
