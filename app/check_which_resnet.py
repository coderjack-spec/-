import torch
import os

print("=" * 80)
print("检查水泥模型结构")
print("=" * 80)

model_files = [
    ("水泥模型 (cement_model_gpu.pth)", "模型存放/cement_model_gpu.pth"),
    ("ResNet34 (final.pth)", "模型存放/final.pth"),
]

for name, path in model_files:
    print(f"\n{'-' * 80}")
    print(f"文件: {name} ({os.path.basename(path)})")
    print(f"{'-' * 80}")
    
    state_dict = torch.load(path, map_location="cpu")
    
    # 找所有layer层
    layer_keys = [k for k in state_dict.keys() if k.startswith("layer")]
    
    # 统计每个layer有多少个block
    layer_blocks = {}
    for k in layer_keys:
        parts = k.split(".")
        layer_id = parts[0]
        block_id = int(parts[1])
        if layer_id not in layer_blocks:
            layer_blocks[layer_id] = set()
        layer_blocks[layer_id].add(block_id)
    
    # 打印
    print(f"  主要结构:")
    for layer_id in sorted(layer_blocks.keys()):
        blocks = sorted(layer_blocks[layer_id])
        print(f"    {layer_id}: blocks {blocks} (共{len(blocks)}个)")
    
    # 打印FC层
    fc_keys = [k for k in state_dict.keys() if "fc" in k]
    print(f"\n  FC层: {fc_keys}")
    
    # 简单判断：如果layer1有3个block (0,1,2) → 就是ResNet34！
    if len(layer_blocks.get("layer1", set())) >= 3:
        print(f"\n  📌 判断: 这应该是 ResNet34 (layer1有3+个blocks)")
    else:
        print(f"\n  📌 判断: 这应该是 ResNet18 (layer1有2个blocks)")

print("\n" + "=" * 80)
print("检查完成")
print("=" * 80)
