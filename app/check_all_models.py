
import torch
import os

# 检查所有水泥模型文件的结构
models_dir = "E:\\编程\\应用\\app\\模型\\水泥识别"
if not os.path.exists(models_dir):
    models_dir = "模型/水泥识别"

model_files = {
    "ResNet18": os.path.join(models_dir, "水泥指标预测模型_ResNet18_11.7M.pth"),
    "ResNet34": os.path.join(models_dir, "水泥指标预测模型_ResNet34_21.3M.pth"),
    "EfficientNet": os.path.join(models_dir, "水泥指标预测模型_EfficientNet-B0_5.3M.pth")
}

for model_name, model_path in model_files.items():
    print(f"\n{'='*80}")
    print(f"检查 {model_name}: {os.path.basename(model_path)}")
    print('='*80)
    
    if not os.path.exists(model_path):
        print("  ✗ 文件不存在!")
        continue
    
    try:
        state_dict = torch.load(model_path, map_location="cpu")
        
        # 检查前缀
        has_model_prefix = any(k.startswith('model.') for k in state_dict.keys())
        has_resnet_prefix = any(k.startswith('resnet.') for k in state_dict.keys())
        print(f"\n  前缀信息:")
        print(f"    有 'model.' 前缀: {has_model_prefix}")
        print(f"    有 'resnet.' 前缀: {has_resnet_prefix}")
        
        # 找到所有FC/分类器相关的键
        fc_keys = [k for k in state_dict.keys() if any(x in k.lower() for x in ['fc', 'classifier'])]
        print(f"\n  FC/分类器相关键 ({len(fc_keys)}个):")
        for key in sorted(fc_keys):
            shape = state_dict[key].shape
            print(f"    {key}: {shape}")
            
            # 如果是权重矩阵，分析维度
            if len(shape) == 2:
                if 'weight' in key.lower():
                    print(f"      → 输入维度: {shape[1]}, 输出维度: {shape[0]}")
                elif 'bias' in key.lower():
                    print(f"      → 偏置维度: {shape[0]}")
                    
        # 统计总参数量
        total_params = sum(v.numel() for v in state_dict.values())
        print(f"\n  总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
        
        # 尝试判断FC层数
        weight_keys = [k for k in fc_keys if 'weight' in k.lower()]
        bias_keys = [k for k in fc_keys if 'bias' in k.lower()]
        
        print(f"\n  结构分析:")
        print(f"    权重键数量: {len(weight_keys)}")
        print(f"    偏置键数量: {len(bias_keys)}")
        
        if len(weight_keys) == 1 and len(bias_keys) == 1:
            print(f"    → 单层FC结构 (Linear)")
        elif len(weight_keys) == 2 and len(bias_keys) == 2:
            print(f"    → 双层FC结构 (Sequential with 2 Linear layers)")
        else:
            print(f"    → 其他结构或复杂结构")
            
    except Exception as e:
        print(f"  ✗ 加载失败: {e}")

print("\n" + "="*80)
print("检查完成!")
print("="*80)
