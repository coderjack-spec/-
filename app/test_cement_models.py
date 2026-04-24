
import torch
import torch.nn as nn
import torchvision.models as models
import os
import timm
from torchvision import transforms
from PIL import Image
import numpy as np

# 定义包装器类
class CementModelWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model.eval()
    
    def forward(self, x):
        with torch.no_grad():
            output = self.model(x)
            if output.dim() == 1:
                output = output.unsqueeze(0)
            return output

# 加载模型函数
def load_cement_model_test(model_path):
    print(f"\n{'='*60}")
    print(f"测试模型: {os.path.basename(model_path)}")
    print(f"{'='*60}")
    
    try:
        if "efficientnet" in model_path.lower():
            print("  使用timm库加载EfficientNet-B0")
            model = timm.create_model("efficientnet_b0", pretrained=False)
            in_dim = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Linear(in_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 4)
            )
            
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location="cpu")
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith("model."):
                        new_key = k.replace("model.", "")
                    elif k.startswith("resnet."):
                        new_key = k.replace("resnet.", "")
                    else:
                        new_key = k
                    new_state_dict[new_key] = v
                model.load_state_dict(new_state_dict)
                print("  ✓ 权重加载成功")
            else:
                print("  ✗ 文件不存在")
            
        elif "resnet34" in model_path.lower():
            print("  使用torchvision加载ResNet34")
            model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            fc_in = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Linear(fc_in, 256),
                nn.ReLU(),
                nn.Linear(256, 4)
            )
            
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location="cpu")
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith("resnet."):
                        new_key = k.replace("resnet.", "")
                    elif k.startswith("model."):
                        new_key = k.replace("model.", "")
                    else:
                        new_key = k
                    new_state_dict[new_key] = v
                model.load_state_dict(new_state_dict)
                print("  ✓ 权重加载成功")
            else:
                print("  ✗ 文件不存在")
        
        else:
            print("  使用torchvision加载ResNet18")
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            fc_in = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Linear(fc_in, 256),
                nn.ReLU(),
                nn.Linear(256, 4)
            )
            
            if os.path.exists(model_path):
                state_dict = torch.load(model_path, map_location="cpu")
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith("resnet."):
                        new_key = k.replace("resnet.", "")
                    elif k.startswith("model."):
                        new_key = k.replace("model.", "")
                    else:
                        new_key = k
                    new_state_dict[new_key] = v
                model.load_state_dict(new_state_dict)
                print("  ✓ 权重加载成功")
            else:
                print("  ✗ 文件不存在")
        
        wrapped_model = CementModelWrapper(model)
        
        # 创建一个随机输入进行测试
        dummy_input = torch.randn(1, 3, 224, 224)
        print(f"\n  输入形状: {dummy_input.shape}")
        
        with torch.no_grad():
            output = wrapped_model(dummy_input)
        
        print(f"  输出形状: {output.shape}")
        print(f"  输出值: {output.cpu().numpy().flatten()}")
        
        # 检查输出是否合理
        output_np = output.cpu().numpy().flatten()
        if np.all(np.abs(output_np) &lt; 0.1):
            print("  ⚠️ 警告: 输出值都很小，可能权重未正确加载！")
        else:
            print("  ✓ 输出值看起来正常")
        
        print(f"\n  标签顺序:")
        print(f"    0: Slump (坍落度)")
        print(f"    1: Slump_flow (坍落度扩展度)")
        print(f"    2: Cohesion (凝聚性)")
        print(f"    3: Aggregate_coating (骨料包裹性)")
        
        return wrapped_model
        
    except Exception as e:
        print(f"  ✗ 加载失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# 测试所有水泥模型
def main():
    print("水泥模型测试工具")
    print("="*60)
    
    models_dir = "E:\\编程\\应用\\app\\模型\\水泥识别"
    if not os.path.exists(models_dir):
        models_dir = "模型/水泥识别"
    
    model_files = [
        os.path.join(models_dir, "水泥指标预测模型_ResNet18_11.7M.pth"),
        os.path.join(models_dir, "水泥指标预测模型_ResNet34_21.3M.pth"),
        os.path.join(models_dir, "水泥指标预测模型_EfficientNet-B0_5.3M.pth"),
    ]
    
    for model_file in model_files:
        load_cement_model_test(model_file)
    
    print("\n" + "="*60)
    print("测试完成")
    print("="*60)

if __name__ == "__main__":
    main()

