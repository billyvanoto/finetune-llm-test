# Unsloth
pip3 install unsloth trl peft accelerate bitsandbytes

# PyTorch
pip3 install torch==2.7.1 torchvision --extra-index-url https://download.pytorch.org/whl/cu128

(need overide PyTorch deps like this because of the need to use 5070 with sm_120 and xformers compability)