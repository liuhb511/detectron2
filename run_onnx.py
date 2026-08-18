import cv2
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import cm
import os


class ONNXDetector:
    def __init__(self, onnx_model_path):
        # 加载ONNX模型
        self.session = ort.InferenceSession(onnx_model_path)

        # 获取输入输出信息
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [output.name for output in self.session.get_outputs()]

        print(f"模型输入: {self.input_name}, 形状: {self.input_shape}")
        print(f"模型输出: {self.output_names}")

        # 颜色映射，用于不同类别的可视化
        self.colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
                       (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0)]

    def preprocess(self, image_path):
        """预处理图像，与导出时保持一致"""
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")

        original_height, original_width = image.shape[:2]
        print(f"原始图像尺寸: {original_width}x{original_height}")

        # 调整大小到模型期望的尺寸
        target_size = 512
        image_resized = cv2.resize(image, (target_size, target_size))

        # 预处理（与训练和导出时一致）
        image_processed = image_resized.astype(np.float32)
        mean = np.array([103.53, 116.28, 123.675])  # BGR顺序
        image_processed -= mean

        # 转换为CHW格式
        image_processed = image_processed.transpose(2, 0, 1)

        return image_processed, original_width, original_height, image_resized

    def predict(self, image_path, confidence_threshold=0.5):
        """进行预测"""
        # 预处理
        input_image, orig_w, orig_h, resized_image = self.preprocess(image_path)

        print(f"预处理后形状: {input_image.shape}")

        # 推理
        outputs = self.session.run(self.output_names, {self.input_name: input_image})

        # 解析输出
        boxes, classes, masks, scores, image_size = outputs

        print(f"原始检测数量: {len(scores)}")

        # 过滤低置信度的检测
        valid_indices = np.where(scores > confidence_threshold)[0]

        results = {
            'boxes': boxes[valid_indices] if len(valid_indices) > 0 else np.array([]),
            'classes': classes[valid_indices] if len(valid_indices) > 0 else np.array([]),
            'masks': masks[valid_indices] if len(valid_indices) > 0 else np.array([]),
            'scores': scores[valid_indices] if len(valid_indices) > 0 else np.array([]),
            'original_size': (orig_w, orig_h),
            'resized_image': resized_image
        }

        return results

    def print_results(self, results):
        """打印检测结果"""
        if len(results['scores']) == 0:
            print("没有检测到任何对象")
            return

        print(f"\n检测到 {len(results['scores'])} 个对象:")
        print("-" * 50)
        for i in range(len(results['scores'])):
            print(f"对象 {i + 1}:")
            print(f"  类别: {results['classes'][i]}")
            print(f"  置信度: {results['scores'][i]:.4f}")

            if len(results['boxes'][i]) >= 4:
                x1, y1, x2, y2 = results['boxes'][i][:4]
                print(f"  边界框: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
                print(f"  尺寸: {x2 - x1:.1f} x {y2 - y1:.1f}")

            if i < len(results['masks']):
                mask = results['masks'][i]
                print(f"  掩码形状: {mask.shape}")
                print(f"  掩码非零像素: {np.sum(mask > 0.5)}")

            print()

    def visualize_results(self, results, save_path=None):
        """可视化检测结果 - 更精确的掩码处理"""
        if len(results['scores']) == 0:
            print("没有检测结果可可视化")
            return

        image = results['resized_image']
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image_rgb)

        for i in range(len(results['scores'])):
            # 获取边界框
            x1, y1, x2, y2 = results['boxes'][i][:4]
            bbox_width = x2 - x1
            bbox_height = y2 - y1

            # 选择颜色
            color = self.colors[i % len(self.colors)]
            color_normalized = (color[0] / 255, color[1] / 255, color[2] / 255)

            # 绘制边界框
            rect = patches.Rectangle(
                (x1, y1), bbox_width, bbox_height,
                linewidth=2, edgecolor=color_normalized, facecolor='none'
            )
            ax.add_patch(rect)

            # 添加标签
            label = f'Class: {results["classes"][i]}, Score: {results["scores"][i]:.3f}'
            ax.text(
                x1, y1 - 10, label,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color_normalized, alpha=0.7),
                fontsize=10, color='white'
            )

            # 绘制掩码（如果有）
            if i < len(results['masks']):
                mask = results['masks'][i]

                # 处理掩码维度
                if mask.ndim == 3 and mask.shape[0] == 1:
                    mask = mask[0]  # [1, 28, 28] -> [28, 28]

                print(f"对象 {i}: 原始掩码形状 {mask.shape}")

                # 方法3：在边界框区域内精确放置掩码
                # 将28x28掩码上采样到边界框尺寸
                bbox_mask_resized = cv2.resize(
                    mask,
                    (int(bbox_width), int(bbox_height)),
                    interpolation=cv2.INTER_NEAREST
                )

                # 在原始尺寸上进行二值化
                binary_bbox_mask = bbox_mask_resized > 0.5

                # 创建全图掩码
                full_mask = np.zeros((image.shape[0], image.shape[1]), dtype=bool)

                # 计算边界框在图像中的整数坐标
                x1_int, y1_int = int(x1), int(y1)
                x2_int, y2_int = int(x2), int(y2)

                # 确保坐标在图像范围内
                x1_int = max(0, x1_int)
                y1_int = max(0, y1_int)
                x2_int = min(image.shape[1], x2_int)
                y2_int = min(image.shape[0], y2_int)

                # 计算掩码在边界框内的实际尺寸
                mask_height, mask_width = binary_bbox_mask.shape
                actual_height = min(mask_height, y2_int - y1_int)
                actual_width = min(mask_width, x2_int - x1_int)

                if actual_height > 0 and actual_width > 0:
                    # 将掩码放置到正确位置
                    full_mask[y1_int:y1_int + actual_height, x1_int:x1_int + actual_width] = \
                        binary_bbox_mask[:actual_height, :actual_width]

                print(f"  有效掩码区域: {np.count_nonzero(full_mask)} 像素")

                # 创建彩色掩码
                colored_mask = np.zeros((*full_mask.shape, 3))
                colored_mask[full_mask] = color_normalized

                # 叠加掩码
                ax.imshow(colored_mask, alpha=0.9)

        ax.set_title(f'检测结果 - 共检测到 {len(results["scores"])} 个对象')
        ax.axis('off')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"结果已保存到: {save_path}")

        plt.show()

    def process_folder(self, folder_path, output_folder=None, confidence_threshold=0.5):
        """处理整个文件夹的图像"""
        if not os.path.exists(folder_path):
            print(f"文件夹不存在: {folder_path}")
            return

        # 创建输出文件夹
        if output_folder and not os.path.exists(output_folder):
            os.makedirs(output_folder)

        # 支持的图像格式
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

        # 遍历文件夹
        for filename in os.listdir(folder_path):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(folder_path, filename)
                print(f"\n处理图像: {filename}")

                try:
                    # 进行预测
                    results = self.predict(image_path, confidence_threshold)

                    # 打印结果
                    self.print_results(results)

                    # 保存可视化结果
                    if output_folder:
                        output_path = os.path.join(output_folder, f"result_{filename}")
                        self.visualize_results(results, save_path=output_path)
                    else:
                        self.visualize_results(results)

                except Exception as e:
                    print(f"处理图像 {filename} 时出错: {e}")


def main():
    """主函数 - 演示各种功能"""
    # 初始化检测器
    detector = ONNXDetector("models/ONNX/JQ.onnx")  # 替换为您的ONNX模型路径

    # 示例1: 单张图像检测
    print("=== 单张图像检测 ===")
    image_path = "test_data/temp/6.PNG"  # 替换为您的测试图像
    results = detector.predict(image_path, confidence_threshold=0.8)
    detector.print_results(results)
    detector.visualize_results(results, save_path="outputs/6.png")

    # 示例2: 处理整个文件夹
    print("\n=== 处理文件夹 ===")
    folder_path = "X:/Doo/seg/detectron2-main/DATA/DBXH/coco2019/train2019"  # 替换为您的文件夹路径
    output_folder = "outputs/batch_results"
    # detector.process_folder(folder_path, output_folder, confidence_threshold=0.5)

    # 示例3: 批量测试不同置信度阈值
    print("\n=== 置信度阈值测试 ===")
    confidence_levels = [0.3, 0.5, 0.7, 0.9]
    for conf in confidence_levels:
        results = detector.predict(image_path, confidence_threshold=conf)
        print(f"置信度阈值 {conf}: 检测到 {len(results['scores'])} 个对象")


if __name__ == "__main__":
    main()