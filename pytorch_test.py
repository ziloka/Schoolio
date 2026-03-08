import torch
# This will fail if there's a real compatibility problem
t = torch.randn(256, 256, device='cuda')
r = torch.mm(t, t)
print('Basic CUDA matmul: OK')
print(f'Compute capability: {torch.cuda.get_device_capability()}')