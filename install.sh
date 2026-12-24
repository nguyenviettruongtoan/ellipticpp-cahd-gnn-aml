#!/bin/sh
set -eu
variant=${1:-cpu}
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/"$variant"
python -m pip install pyg-lib==0.5.0 -f "https://data.pyg.org/whl/torch-2.6.0+$variant.html"
python -m pip install -r requirements.txt
