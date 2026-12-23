set -e
cd "$1"
python3 ../heterogeneous_fedgan.py --seed 44 --out initial --rounds 100 --local-steps 20
python3 ../heterogeneous_fedgan.py --seed 44 --out tuned --resume initial --rounds 30 --local-steps 10
