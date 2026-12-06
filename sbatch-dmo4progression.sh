#!/bin/bash

#SBATCH --time=96:00:00
#SBATCH --job-name=aws_sync
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mail-user=n.ireson@sheffield.ac.uk
#SBATCH --output=dmo4progression-%x.%j.out
#SBATCH --error=dmo4progression-%x.%j.err
module load Python/3.14.2-GCCcore-15.2.0

mkdir -p /mnt/parscratch/users/$USER/
export VENV_HOME="/mnt/parscratch/users/$USER/.venvs"
python -m venv "$VENV_HOME/dmo4progression"
source "$VENV_HOME/dmo4progression/bin/activate"
python --version
which python
pip install --upgrade pip
# show additionally exposes packages installed alongside the Python interpreter.
python -m pip list

cp -r /users/$USER/dmo4progression /mnt/parscratch/users/$USER/
cd /mnt/parscratch/users/$USER/dmo4progression
# python -m pip install -r requirements.txt
cat requirements.txt | grep -Eo '(^[^#]+)' | xargs -n 1 pip install

# Run the Python script using srun, which can leverage MPI
cd src
echo 'DATA_DIR="/users/${USER}/data/dmos/Dataset"' > .env
python run_experiments.py
