#!/usr/bin/env bash
# Download subject #89335547's 18 sessions (course Box link, ~4.5 GB) into a
# directory (default: <repo>/data), skipping files already present, then check
# every file is real HDF5 (not a Box error page).
#
#   scripts/download_single_user.sh [dest_dir] [max_files]
set -euo pipefail
SHARE=3xc4nwpfjfpo6ydjs94t0v2kuq37d5eg
dest=${1:-$(cd "$(dirname "$0")/.." && pwd)/data}
max=${2:-1000}
mkdir -p "$dest"
cd "$dest"

page=$(curl -sfL "https://ucla.box.com/s/$SHARE")
ids=$(grep -o '"typedID":"f_[0-9]*"' <<<"$page" | grep -o '[0-9]*' || true)
names=$(grep -o '"name":"[^"]*\.hdf5"' <<<"$page" | sed 's/"name":"//;s/"$//' || true)
[[ -n "$ids" && $(wc -l <<<"$ids") -eq $(wc -l <<<"$names") ]] || {
  echo "could not parse the Box file list" >&2; exit 1; }

n=0
while read -r id name; do
  (( n++ < max )) || break
  [[ -f "$name" ]] && continue
  curl -sfL -o "$name.part" \
    "https://ucla.box.com/index.php?rm=box_download_shared_file&shared_name=$SHARE&file_id=f_$id"
  mv "$name.part" "$name"
  echo "downloaded $name"
done < <(paste -d' ' <(echo "$ids") <(echo "$names"))

bad=0
for f in *.hdf5; do
  [[ "$(head -c 8 "$f" | od -An -tx1 | tr -d ' \n')" == 894844460d0a1a0a ]] || {
    echo "NOT HDF5: $f" >&2; bad=1; }
done
echo "$(ls *.hdf5 | wc -l | tr -d ' ') hdf5 files in $dest"
exit $bad
