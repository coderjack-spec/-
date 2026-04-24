
import torch
import torch.nn as nn
import torchvision.models as models
import os
import timm

print("简单模型测试")
print("="*80)

# 测试 ResNet18
print("\n1. 测试 ResNet18 (原模型)")
print("-"*80)
model18 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
fc_in = model18.fc.in_features
model18.fc = nn.Sequential(
    nn.Linear(fc_in, 256),
    nn.ReLU(),
    nn.Linear(256, 4)
)
if os.path.exists("cement_model_gpu.pth"):
    state_dict = torch.load("cement_model_gpu.pth", map_location="cpu")
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("resnet."):
            new_key = k.replace("resnet.", "")
        elif k.startswith("model."):
            new_key = k.replace("model.", "")
        else:
            new_key = k
        new_state_dict[new_key] = v
    model18.load_state_dict(new_state_dict)
    print("✓ ResNet18 权重加载成功")
    
    # 测试输入
    dummy = torch.randn(1, 3, 224, 224)
    model18.eval()
    with torch.no_grad():
        out = model18(dummy)
    print(f"ResNet18 输出: {out.numpy().flatten()}")


# 测试 ResNet34
print("\n2. 测试 ResNet34")
print("-"*80)
model34 = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
fc_in = model34.fc.in_features
model34.fc = nn.Sequential(
    nn.Linear(fc_in, 256),
    nn.ReLU(),
    nn.Linear(256, 4)
)
if os.path.exists("feature2_resnet34_21.3M.pth"):
    state_dict = torch.load("feature2_resnet34_21.3M.pth", map_location="cpu")
    print(f"ResNet34 state_dict 键数: {len(state_dict)}")
    
    # 看看fc层
    print("\nResNet34 fc相关的键:")
    for k in state_dict.keys():
        if "fc" in k or "linear" in k or "classifier" in k:
            print(f"  {k}: {state_dict[k].shape}")
    
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("resnet."):
            new_key = k.replace("resnet.", "")
        elif k.startswith("model."):
            new_key = k.replace("model.", "")
        else:
            new_key = k
        new_state_dict[new_key] = v
    
    # 尝试单层FC
    print("\n尝试单层FC:")
    model34_single = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    fc_in = model34_single.fc.in_features
    model34_single.fc = nn.Linear(fc_in, 4)
    
    try:
        model34_single.load_state_dict(new_state_dict, strict=False)
        print("✓ 单层FC加载成功")
        model34_single.eval()
        dummy = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = model34_single(dummy)
        print(f"单层FC输出: {out.numpy().flatten()}")
    except Exception as e:
        print(f"加载失败: {e}")
    
    # 尝试两层FC (256)
    print("\n尝试两层FC (256):")
    try:
        model34.load_state_dict(new_state_dict, strict=False)
        print("✓ 两层FC加载成功")
        model34.eval()
        dummy = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = model34(dummy)
        print(f"两层FC输出: {out.numpy().flatten()}")
    except Exception as e:
        print(f"加载失败: {e}")


# 测试 EfficientNet
print("\n3. 测试 EfficientNet-B0")
print("-"*80)
eff = timm.create_model("efficientnet_b0", pretrained=False)
in_dim = eff.classifier.in_features
eff.classifier = nn.Sequential(
    nn.Linear(in_dim, 128),
    nn.ReLU(),
    nn.Linear(128, 4)
)
if os.path.exists("feature2_efficientnet_b0_5.3M.pth"):
    state_dict = torch.load("feature2_efficientnet_b0_5.3M.pth", map_location="cpu")
    print(f"EfficientNet state_dict 键数: {len(state_dict)}")
    
    # 看看classifier层
    print("\nEfficientNet classifier相关的键:")
    for k in state_dict.keys():
        if "classifier" in k or "fc" in k or "linear" in k:
            print(f"  {k}: {state_dict[k].shape}")
    
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            new_key = k.replace("model.", "")
        elif k.startswith("resnet."):
            new_key = k.replace("resnet.", "")
        else:
            new_key = k
        new_state_dict[new_key] = v
    
    # 尝试单层
    print("\n尝试单层FC:")
    eff_single = timm.create_model("efficientnet_b0", pretrained=False)
    in_dim = eff_single.classifier.in_features
    eff_single.classifier = nn.Linear(in_dim, 4)
    
    try:
        eff_single.load_state_dict(new_state_dict, strict=False)
        print("✓ 单层FC加载成功")
        eff_single.eval()
        dummy = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = eff_single(dummy)
        print(f"单层FC输出: {out.numpy().flatten()}")
    except Exception as e:
        print(f"加载失败: {e}")
    
    # 尝试两层 (128)
    print("\n尝试两层FC (128):")
    try:
        eff.load_state_dict(new_state_dict, strict=False)
        print("✓ 两层FC加载成功")
        eff.eval()
        dummy = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = eff(dummy)
        print(f"两层FC输出: {out.numpy().flatten()}")
    except Exception as e:
        print(f"加载失败: {e}")
    
    # 尝试两层 (256)
    print("\n尝试两层FC (256):")
    eff256 = timm.create_model("efficientnet_b0", pretrained=False)
    in_dim = eff256.classifier.in_features
    eff256.classifier = nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 4)
    )
    try:
        eff256.load_state_dict(new_state_dict, strict=False)
        print("✓ 两层FC (256) 加载成功")
        eff256.eval()
        dummy = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = eff256(dummy)
        print(f"两层FC (256) 输出: {out.numpy().flatten()}")
    except Exception as e:
        print(f"加载失败: {e}")


print("\n" + "="*80)
print("测试完成")
print("="*80)

