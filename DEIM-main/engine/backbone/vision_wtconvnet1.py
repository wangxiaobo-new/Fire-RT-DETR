import torch
from torchinfo import summary
from wtconvnext.wtconvnext import wtconvnext_tiny

# 创建模型
model = wtconvnext_tiny(pretrained=False, num_classes=1000)

# 1) 打印模型摘要（包含参数量、输出尺寸等）
# 输入形状 (batch, channels, height, width)
summary(model, input_size=(1, 3, 224, 224), col_names=["input_size", "output_size", "num_params"])

# 2) 导出计算图（需要 torchviz）
try:
    from torchviz import make_dot
    x = torch.randn(1, 3, 224, 224)
    y = model(x)
    make_dot(y, params=dict(model.named_parameters())).render("wtconvnext_tiny", format="pdf")
    print("计算图已导出为 wtconvnext_tiny.pdf")
except Exception as e:
    print("导出计算图失败：", e)