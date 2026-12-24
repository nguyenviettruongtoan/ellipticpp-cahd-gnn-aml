#!/bin/sh
set -eu
mkdir -p data
while read -r digest path; do
  curl -fL --retry 3 "https://huggingface.co/datasets/AI4FinTech/ellipticpp/resolve/9a63862a1f58314639c95b552d7575ed44f1ad4b/${path#data/}" -o "$path.part"
  echo "$digest  $path.part" | sha256sum -c -
  mv "$path.part" "$path"
done < checksums
