
import torch
import torch.nn as nn
import torchvision.models as models
import os
import timm
from torchvision import transforms
from PIL import Image
import numpy as np

# 创建一个假的测试图片
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 创建一个测试图片
test_img = Image.new('RGB', (224, 224), color='red')
tensor = transform(test_img).unsqueeze(0)

print("="*80)
print("开始测试模型加载和预测")
print("="*80)

models_dir = "E:\\编程\\应用\\app\\模型\\水泥识别"
if not os.path.exists(models_dir):
    models_dir = "模型/水泥识别"

model_files = [
    ("ResNet18", os.path.join(models_dir, "水泥指标预测模型_ResNet18_11.7M.pth")),
    ("ResNet34", os.path.join(models_dir, "水泥指标预测模型_ResNet34_21.3M.pth")),
    ("EfficientNet", os.path.join(models_dir, "水泥指标预测模型_EfficientNet-B0_5.3M.pth")),
]

for model_name, model_path in model_files:
    print(f"\n{'='*80}")
    print(f"测试 {model_name}")
    print(f"文件: {model_path}")
    print('='*80)
    
    if not os.path.exists(model_path):
        print("  ❌ 文件不存在!")
        continue
    
    try:
        # 先加载 state_dict 看看结构
        state_dict = torch.load(model_path, map_location="cpu")
        print(f"  ✅ 成功加载 state_dict")
        print(f"  包含 {len(state_dict)} 个键")
        
        # 查看分类器相关的键
        fc_keys = [k for k in state_dict.keys() if 'fc' in k.lower() or 'classifier' in k.lower()]
        print(f"\n  分类器相关键:")
        for key in sorted(fc_keys):
            print(f"    {key}: {state_dict[key].shape}")
        
        # 检查前缀
        has_model_prefix = any(k.startswith('model.') for k in state_dict.keys())
        has_resnet_prefix = any(k.startswith('resnet.') for k in state_dict.keys())
        print(f"\n  前缀检查:")
        print(f"    有 'model.' 前缀: {has_model_prefix}")
        print(f"    有 'resnet.' 前缀: {has_resnet_prefix}")
        
        # 清理前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('model.'):
                new_key = k.replace('model.', '')
            elif k.startswith('resnet.'):
                new_key = k.replace('resnet.', '')
            else:
                new_key = k
            new_state_dict[new_key] = v
        
        # 分析应该用什么结构
        fc_weight_keys = [k for k in new_state_dict.keys() if ('fc' in k.lower() or 'classifier' in k.lower()) and 'weight' in k.lower()]
        num_layers = len(fc_weight_keys)
        print(f"\n  分析结构:")
        print(f"    FC权重键数量: {num_layers}")
        print(f"    FC权重键: {fc_weight_keys}")
        
        # 创建模型
        if 'efficientnet' in model_path.lower():
            print(f"\n  创建 EfficientNet-B0...")
            model = timm.create_model('efficientnet_b0', pretrained=False)
            in_dim = model.classifier.in_features
            print(f"    分类器输入维度: {in_dim}")
            
            if num_layers == 1:
                print(f"    使用单层结构")
                model.classifier = nn.Linear(in_dim, 4)
            else:
                print(f"    使用双层结构 (128中间层)")
                model.classifier = nn.Sequential(
                    nn.Linear(in_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, 4)
                )
        elif 'resnet34' in model_path.lower():
            print(f"\n  创建 ResNet34...")
            model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            fc_in = model.fc.in_features
            print(f"    FC输入维度: {fc_in}")
            
            if num_layers == 1:
                print(f"    使用单层结构")
                model.fc = nn.Linear(fc_in, 4)
            else:
                print(f"    使用双层结构 (256中间层)")
                model.fc = nn.Sequential(
                    nn.Linear(fc_in, 256),
                    nn.ReLU(),
                    nn.Linear(256, 4)
                )
        else:
            print(f"\n  创建 ResNet18...")
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            fc_in = model.fc.in_features
            print(f"    FC输入维度: {fc_in}")
            
            if num_layers == 1:
                print(f"    使用单层结构")
                model.fc = nn.Linear(fc_in, 4)
            else:
                print(f"    使用双层结构 (256中间层)")
                model.fc = nn.Sequential(
                    nn.Linear(fc_in, 256),
                    nn.ReLU(),
                    nn.Linear(256, 4)
                )
        
        # 加载权重
        print(f"\n  尝试加载权重...")
        model.load_state_dict(new_state_dict, strict=True)
        print(f"  ✅ 权重加载成功!")
        
        # 预测测试
        model.eval()
        with torch.no_grad():
            out = model(tensor)
        
        print(f"\n  预测结果:")
        result = out.squeeze(0).numpy()
        print(f"    Slump: {result[0]:.4f}")
        print(f"    Slump_flow: {result[1]:.4f}")
        print(f"    Cohesion: {result[2]:.4f}")
        print(f"    Aggregate_coating: {result[3]:.4f}")
        
        # 检查是不是太奇怪了
        if np.all(np.abs(result) &lt; 0.1):
            print(f"\n  ⚠️ 警告: 输出值都很小，可能权重加载有问题!")
        else:
            print(f"\n  ✅ 输出正常!")
        
    except Exception as e:
        print(f"\n  ❌ 失败: {str(e)}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*80}")
print("测试完成")
print('='*80)
