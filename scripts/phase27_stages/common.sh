set -u; cd /users/gsundar/projects/MIRA
export PYTHONPATH=. PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$HOME/envs/mira-vllm/bin:$PATH
PY=$HOME/envs/mira-vllm/bin/python
notify() { curl -s -m 10 -d "$1" "https://ntfy.sh/mira-g5x7k2-status" >/dev/null 2>&1 || true; }
