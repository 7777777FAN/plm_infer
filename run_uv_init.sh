uv venv --python 3.12 /home/godx/sa3va
source /home/godx/sa3va/bin/activate

uv pip install transformers==5.2.0
uv pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0

# 网友编译的适用于torch2.10的flash attn
# uv pip install "https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.10-cp312/flash_attn-2.8.3%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

# 2.8.3
# uv pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
# 2.8.1
uv pip installhttps://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

uv pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

# uv pip install 'git+https://github.com/facebookresearch/detectron2.git' --no-build-isolation
uv pip install 'git+https://github.com/InternLM/xtuner.git' # for samtok inference

uv pip install deepspeed
uv pip install decord
uv pip install flashinfer-python
uv pip install hydra-core
uv pip install pycocotools
uv pip install flash-linear-attention
uv pip install causal-conv1d

