
import torch
import os

# 检查ResNet34模型文件
model_path = "E:\\编程\\应用\\app\\模型\\水泥识别\\水泥指标预测模型_ResNet34_21.3M.pth"
if not os.path.exists(model_path):
    model_path = "模型/水泥识别/水泥指标预测模型_ResNet34_21.3M.pth"

print(f"检查模型: {model_path}")
print("="*80)

try:
    state_dict = torch.load(model_path, map_location="cpu")
    
    print("\n模型权重键:")
    for key in list(state_dict.keys())[:20]:
        print(f"  {key}: {state_dict[key].shape}")
    
    print(f"\n总共 {len(state_dict)} 个参数")
    
    # 检查分类器相关的键
    print("\n分类器相关键:")
    fc_keys = [k for k in state_dict.keys() if 'fc' in k.lower() or 'classifier' in k.lower()]
    for key in fc_keys:
        print(f"  {key}: {state_dict[key].shape}")
    
    # 检查是否有前缀
    print("\n检查前缀:")
    has_model_prefix = any(k.startswith('model.') for k in state_dict.keys())
    has_resnet_prefix = any(k.startswith('resnet.') for k in state_dict.keys())
    print(f"  有 'model.' 前缀: {has_model_prefix}")
    print(f"  有 'resnet.' 前缀: {has_resnet_prefix}")
    
    # 尝试分析结构
    print("\n尝试分析模型结构:")
    fc_weight_keys = [k for k in state_dict.keys() if 'fc' in k.lower() and 'weight' in k.lower()]
    fc_bias_keys = [k for k in state_dict.keys() if 'fc' in k.lower() and 'bias' in k.lower()]
    
    print(f"  FC weight keys: {fc_weight_keys}")
    print(f"  FC bias keys: {fc_bias_keys}")
    
    if len(fc_weight_keys) == 1:
        print(f"  单层FC: {fc_weight_keys[0]} -&gt; {state_dict[fc_weight_keys[0]].shape}")
    elif len(fc_weight_keys) &gt;= 2:
        print(f"  多层FC: {len(fc_weight_keys)} layers")
        for i, key in enumerate(fc_weight_keys):
            print(f"    Layer {i+1}: {key} -&gt; {state_dict[key].shape}")
        
except Exception as e:
    print(f"加载失败: {e}")
    import traceback
    traceback.print_exc()

