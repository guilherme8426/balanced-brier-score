#!/usr/bin/env bash
# Creates settings/env with everything needed for training, calibration and the notebooks.
#
#   bash settings/setup_env.sh
#   PYTHON=/path/to/python3.10 bash settings/setup_env.sh    # use another interpreter
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3.10}

if [ -d env ]; then
    echo "settings/env already exists. Delete it first to recreate it."
    exit 1
fi

"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Python 3.10 is required, found " + sys.version.split()[0]'

"$PYTHON" -m venv env
env/bin/pip install --upgrade pip wheel setuptools
env/bin/pip install -r requirements.txt

echo "Done. Activate it with: source settings/env/bin/activate"
