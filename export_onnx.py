import torch
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.export import TracingAdapter
import cv2
import numpy as np


def export_onnx_with_adapter(config_path, weights_path, output_path, sample_image_path):
    """
    使用TracingAdapter导出ONNX
    """
    # 设置配置
    cfg = get_cfg()
    cfg.merge_from_file(config_path)
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.DEVICE = "cpu"
    cfg.freeze()

    print(f"导出配置 - 类别数: {cfg.MODEL.ROI_HEADS.NUM_CLASSES}")

    # 构建模型
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()

    # 准备输入图像
    image = cv2.imread(sample_image_path)
    image = cv2.resize(image, (512, 512))
    image = image.astype(np.float32)
    mean = np.array([103.53, 116.28, 123.675])
    image -= mean
    image = image.transpose(2, 0, 1)
    image_tensor = torch.from_numpy(image)

    print(f"输入张量形状: {image_tensor.shape}")

    # 创建TracingAdapter
    def inference(model, inputs):
        # 使用do_postprocess=False返回原始输出
        return model.inference(inputs, do_postprocess=False)

    traceable_model = TracingAdapter(model, [{"image": image_tensor}], inference)

    # 导出ONNX
    try:
        with torch.no_grad():
            torch.onnx.export(
                traceable_model,
                (image_tensor,),  # 注意这里传递的是元组
                output_path,
                input_names=["x.1"],
                output_names=["boxes", "classes", "masks", "scores", "image_size"],
                opset_version=11,
                dynamic_axes={
                    "x.1": {0: "batch_size", 1: "channels", 2: "height", 3: "width"},
                    "boxes": {0: "num_detections"},
                    "classes": {0: "num_detections"},
                    "masks": {0: "num_detections"},
                    "scores": {0: "num_detections"},
                },
                verbose=True
            )
        print(f"ONNX模型成功导出到: {output_path}")

    except Exception as e:
        print(f"导出失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    config_path = "models/JQ.yaml"
    weights_path = "models/JQ.pth"
    output_path = "outputs/model_adapter.onnx"
    sample_image_path = "X:/Doo/seg/detectron2-main/DATA/DBXH/coco2019/train2019/1.png"

    export_onnx_with_adapter(config_path, weights_path, output_path, sample_image_path)