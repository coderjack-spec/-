import torch
import os

print("=" * 80)
print("检查Feature1（砂石）模型")
print("=" * 80)

model_files = [
    ("MobileNetV2", "模型存放/trained_mobilenetv2.pth"),
    ("ShuffleNetV2", "模型存放/shufflenetv2_best.pth"),
]

for name, path in model_files:
    print(f"\n{'-' * 80}")
    print(f"模型: {name}")
    print(f"{'-' * 80}")
    
    if not os.path.exists(path):
        print(f"  ❌ 文件不存在: {path}")
        continue
        
    state_dict = torch.load(path, map_location="cpu")
    
    print(f"  ✅ 加载成功，共{len(state_dict)}个key")
    print(f"\n  前10个key:")
    for i, k in enumerate(list(state_dict.keys())[:10]):
        print(f"    [{i}] {k}")
        
    # 看看有没有前缀
    has_prefix = False
    prefix_candidate = None
    for k in state_dict.keys():
        if k.startswith("model.") or k.startswith("mobilenet.") or k.startswith("shufflenet.") or k.startswith("backbone."):
            has_prefix = True
            prefix_candidate = k.split(".")[0]
            break
    
    if has_prefix:
        print(f"\n  ⚠️  发现前缀: '{prefix_candidate}.'")
    else:
        print(f"\n  ✅ 无前缀，应该能直接加载")
    
print("\n" + "=" * 80)
print("检查完成")
print("=" * 80)
