#!/bin/bash

#SBATCH --time=96:00:00
#SBATCH --job-name=dmo4progression
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --mail-user=n.ireson@sheffield.ac.uk
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
module load Python/3.14.2-GCCcore-15.2.0

export VENV_HOME="/mnt/parscratch/users/$USER/.venvs"

# You need to do the following prior to the first time you run the code
#mkdir -p /mnt/parscratch/users/$USER/
#python -m venv "$VENV_HOME/dmo4progression"
#source "$VENV_HOME/dmo4progression/bin/activate"
#python --version
#which python
#pip install --upgrade pip
#python -m pip list
#cp -r /users/$USER/dmo4progression /mnt/parscratch/users/$USER/
#python -m pip install -r requirements.txt

source "$VENV_HOME/dmo4progression/bin/activate"

cd /mnt/parscratch/users/$USER/dmo4progression/src
echo 'DATA_DIR="/users/${USER}/data/dmos/Dataset"' > .env
python run_experiments.py
