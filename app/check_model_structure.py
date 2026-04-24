
import torch
import os

def check_state_dict(model_path, name):
    print(f"\n{'='*80}")
    print(f"{name}")
    print(f"{'='*80}")
    print(f"文件: {model_path}")
    
    if not os.path.exists(model_path):
        print("文件不存在!")
        return
    
    state_dict = torch.load(model_path, map_location="cpu")
    
    print(f"\n键数量: {len(state_dict)}")
    print(f"\n前20个键:")
    for i, k in enumerate(list(state_dict.keys())[:20]):
        print(f"  {i}: {k}")
    
    if len(state_dict.keys()) &gt; 20:
        print(f"  ... 还有 {len(state_dict.keys()) - 20} 个键")
    
    # 查看分类器层
    print(f"\n分类器相关的键:")
    for k in state_dict.keys():
        if any(keyword in k.lower() for keyword in ["fc", "classifier", "linear"]):
            print(f"  {k}: {state_dict[k].shape}")
    
    # 检查是否有前缀
    print(f"\n前缀检查:")
    has_model_prefix = any(k.startswith("model.") for k in state_dict.keys())
    has_resnet_prefix = any(k.startswith("resnet.") for k in state_dict.keys())
    print(f"  有 'model.' 前缀: {has_model_prefix}")
    print(f"  有 'resnet.' 前缀: {has_resnet_prefix}")
    
    return state_dict

def main():
    print("检查水泥模型结构")
    print("="*80)
    
    # 三个模型
    model_files = [
        ("ResNet18", "cement_model_gpu.pth"),
        ("ResNet34", "feature2_resnet34_21.3M.pth"),
        ("EfficientNet-B0", "feature2_efficientnet_b0_5.3M.pth"),
    ]
    
    state_dicts = {}
    for name, path in model_files:
        state_dicts[name] = check_state_dict(path, name)
    
    print("\n" + "="*80)
    print("检查完成")
    print("="*80)

if __name__ == "__main__":
    main()

