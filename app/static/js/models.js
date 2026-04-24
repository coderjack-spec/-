// 模型配置文件
// 格式: 模块名称|模型名称|模型路径

const MODELS_CONFIG = {
    // 模块1: 砂石种类识别
    feature1: [
        { name: "trained_mobilenetv2.pth", path: "模型存放/trained_mobilenetv2.pth" }
    ],

    // 模块2: 水泥指标预测
    feature2: [
        { name: "cement_model_gpu.pth", path: "模型存放/cement_model_gpu.pth" }
    ],

    // 模块3: 混凝土强度预测 - 强度预测
    feature3_strength: [
        { name: "混凝土强度预测模型_XGBoost.pkl", path: "模型存放/混凝土强度预测模型_XGBoost.pkl" }
    ],

    // 模块3: 混凝土强度预测 - 配比推荐
    feature3_recommend: [
        { name: "concrete_xgb_v1.json", path: "模型存放/concrete_xgb_v1.json" }
    ]
};

// 导出配置
if (typeof module !== 'undefined' && module.exports) {
    module.exports = MODELS_CONFIG;
}