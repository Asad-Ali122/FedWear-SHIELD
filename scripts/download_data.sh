#!/usr/bin/env bash
# Downloads PAMAP2 and MHEALTH from the UCI Machine Learning Repository into ./data
set -euo pipefail
mkdir -p data && cd data
if [ ! -d PAMAP2_Dataset/Protocol ]; then
  curl -L -o pamap2.zip "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip"
  unzip -q -o pamap2.zip
  [ -f PAMAP2_Dataset.zip ] && unzip -q -o PAMAP2_Dataset.zip
  rm -f pamap2.zip PAMAP2_Dataset.zip
fi
if [ ! -d MHEALTHDATASET ]; then
  curl -L -o mhealth.zip "https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip"
  unzip -q -o mhealth.zip
  [ -f MHEALTHDATASET.zip ] && unzip -q -o MHEALTHDATASET.zip
  rm -f mhealth.zip MHEALTHDATASET.zip
fi
ls PAMAP2_Dataset/Protocol | head -3; ls MHEALTHDATASET | head -3
echo "Data ready in ./data"
