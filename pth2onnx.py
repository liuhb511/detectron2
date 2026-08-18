import torch
import numpy as np
import cv2
import onnx
import onnxruntime as ort
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.utils.file_io import PathManager
import os
from typing import Dict, List, Tuple


def convert_detectron2_to_onnx(config_file, model_weights, output_onnx_path, confidence_threshold=0.5):
    """
    将 Detectron2 模型转换为 ONNX 格式

    参数:
        config_file: 模型配置文件路径
        model_weights: 训练好的模型权重路径
        output_onnx_path: 输出的 ONNX 文件路径
        confidence_threshold: 置信度阈值
    """
    # 加载配置
    cfg = get_cfg()
    cfg.merge_from_file(config_file)
    cfg.MODEL.WEIGHTS = model_weights
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = confidence_threshold
    cfg.freeze()

    # 创建预测器
    predictor = DefaultPredictor(cfg)

    # 获取模型
    model = predictor.model
    model.eval()

    # 直接导出 backbone 部分，这是最简单的方法
    try:
        # 获取 backbone
        backbone = model.backbone
        backbone.eval()

        # 创建示例输入
        dummy_input = torch.randn(1, 3, 800, 800)

        # 导出 backbone 为 ONNX
        torch.onnx.export(
            backbone,
            dummy_input,
            output_onnx_path.replace(".onnx", "_backbone.onnx"),
            verbose=True,
            input_names=["input_image"],
            output_names=["features"],
            opset_version=11,
            dynamic_axes={
                "input_image": {0: "batch_size", 2: "height", 3: "width"},
            }
        )

        print(f"Backbone ONNX 模型已保存至: {output_onnx_path.replace('.onnx', '_backbone.onnx')}")

        # 尝试导出整个模型
        try:
            # 定义包装器，处理输入格式
            class ModelWrapper(torch.nn.Module):
                def __init__(self, model):
                    super().__init__()
                    self.model = model

                def forward(self, image_tensor):
                    # 确保输入形状正确 (N, C, H, W)
                    if image_tensor.dim() == 5:
                        # 去除多余的维度
                        image_tensor = image_tensor.squeeze(1)

                    # 创建模型期望的输入格式
                    inputs = [{"image": image_tensor}]

                    # 直接调用模型的前向传播
                    with torch.no_grad():
                        return self.model.forward(inputs)

            wrapped_model = ModelWrapper(model)
            wrapped_model.eval()

            # 导出整个模型为 ONNX
            torch.onnx.export(
                wrapped_model,
                dummy_input.unsqueeze(0),  # 添加批次维度
                output_onnx_path,
                verbose=True,
                input_names=["input_image"],
                output_names=["instances"],
                opset_version=11,
                dynamic_axes={
                    "input_image": {0: "batch_size", 2: "height", 3: "width"},
                }
            )

            # 验证 ONNX 模型
            onnx_model = onnx.load(output_onnx_path)
            onnx.checker.check_model(onnx_model)
            print(f"完整模型 ONNX 已保存至: {output_onnx_path}")
            print("ONNX 模型验证成功!")

        except Exception as e:
            print(f"完整模型导出失败: {e}")
            print("已成功导出 backbone 部分")

    except Exception as e:
        print(f"Backbone 导出失败: {e}")
        import traceback
        traceback.print_exc()


class ONNXDetectron2Predictor:
    def __init__(self, onnx_model_path: str, confidence_threshold: float = 0.5):
        """
        初始化 ONNX 模型预测器

        参数:
            onnx_model_path: ONNX 模型文件路径
            confidence_threshold: 置信度阈值
        """
        if not os.path.exists(onnx_model_path):
            raise FileNotFoundError(f"ONNX 模型文件不存在: {onnx_model_path}")

        # 创建 ONNX Runtime 会话
        self.session = ort.InferenceSession(onnx_model_path)
        self.confidence_threshold = confidence_threshold

        # 获取输入输出信息
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        预处理输入图像

        参数:
            image: 输入图像 (BGR格式)

        返回:
            预处理后的图像
        """
        # 转换为 RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 调整尺寸 (根据你的模型输入尺寸调整)
        original_height, original_width = image.shape[:2]
        input_height, input_width = 800, 800  # 根据你的模型调整

        # 保持宽高比的缩放
        scale = min(input_height / original_height, input_width / original_width)
        new_height, new_width = int(original_height * scale), int(original_width * scale)

        # 调整图像尺寸
        resized_image = cv2.resize(image, (new_width, new_height))

        # 创建填充后的图像
        padded_image = np.zeros((input_height, input_width, 3), dtype=np.uint8)
        padded_image[:new_height, :new_width, :] = resized_image

        # 转换为 CHW 格式并归一化
        padded_image = padded_image.transpose(2, 0, 1).astype(np.float32)
        padded_image = padded_image / 255.0

        # 添加批次维度
        padded_image = np.expand_dims(padded_image, axis=0)

        return padded_image, scale, (original_height, original_width)

    def predict(self, image: np.ndarray) -> dict:
        """
        使用 ONNX 模型进行预测

        参数:
            image: 输入图像 (BGR格式)

        返回:
            预测结果
        """
        # 预处理图像
        processed_image, scale, original_size = self.preprocess_image(image)

        # 运行推理
        outputs = self.session.run(
            self.output_names,
            {self.input_name: processed_image}
        )

        # 处理输出
        # 这里需要根据实际的 ONNX 模型输出格式进行调整
        results = {}
        if len(outputs) >= 4:
            results["boxes"] = outputs[0]
            results["classes"] = outputs[1]
            results["scores"] = outputs[2]
            results["masks"] = outputs[3]
        else:
            # 如果输出格式不同，可能需要更复杂的处理
            print(f"警告: 输出格式与预期不符，输出数量: {len(outputs)}")
            for i, output in enumerate(outputs):
                results[f"output_{i}"] = output

        return results


# 使用示例
if __name__ == "__main__":
    # 模型转换
    config_file = "models/XQY.yaml"  # 替换为你的配置文件路径
    model_weights = "models/XQY.pth"  # 替换为你的模型权重路径
    output_onnx_path = "models/ONNX/XQY.onnx"  # 输出的 ONNX 文件路径

    try:
        convert_detectron2_to_onnx(config_file, model_weights, output_onnx_path)
    except Exception as e:
        print(f"模型转换失败: {e}")
        import traceback

        traceback.print_exc()

    # 检查是否成功创建了 ONNX 文件
    backbone_onnx_path = output_onnx_path.replace(".onnx", "_backbone.onnx")
    if os.path.exists(output_onnx_path) or os.path.exists(backbone_onnx_path):
        # 模型推理
        try:
            # 选择要使用的 ONNX 文件
            onnx_path = output_onnx_path if os.path.exists(output_onnx_path) else backbone_onnx_path
            print(f"使用 ONNX 文件: {onnx_path}")

            # 初始化预测器
            predictor = ONNXDetectron2Predictor(onnx_path, confidence_threshold=0.5)

            # 加载图像
            image_path = r'test_data/1.jpg'  # 替换为你的图像路径
            if not os.path.exists(image_path):
                # 创建一个示例图像用于测试
                image = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)
                cv2.imwrite("test_image.jpg", image)
                image_path = "test_image.jpg"
                print("创建测试图像: test_image.jpg")

            image = cv2.imread(image_path)

            # 进行预测
            results = predictor.predict(image)

            # 打印检测结果
            print(f"检测结果: {results.keys()}")
            for key, value in results.items():
                if hasattr(value, 'shape'):
                    print(f"{key}: shape {value.shape}")
                else:
                    print(f"{key}: {type(value)}")

        except Exception as e:
            print(f"模型推理失败: {e}")
            import traceback

            traceback.print_exc()
    else:
        print("ONNX 文件未创建，无法进行推理")