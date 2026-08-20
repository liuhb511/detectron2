from Detector import *

detector = Detector(model_type="IS")

detector.onImage(r'F:/liuhaibo/detectron2-main/DATA/DHTG/coco2019/val2019/0508btl_5.png')

config_file = "models/LG+JQ+BG.yaml"  # 替换为你的配置文件路径
model_weights = "models/LG+JQ+BG.pth"  # 替换为你的模型权重路径
output_onnx_path = "models/ONNX/JQ.onnx"  # 输出的 ONNX 文件路径

# python tools/deploy/export_model.py --config-file models/JQ.yaml --output models/ONNX/JQ.onnx --export-method tracing --format onnx MODEL.WEIGHTS models/JQ.pth MODEL.DEVICE cuda