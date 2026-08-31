import os
import cv2

from Detector import Detector
from detectron2.data import MetadataCatalog
from detectron2.utils.visualizer import Visualizer, ColorMode


INPUT_DIR = r"F:/liuhaibo/datasets/test/DBXH/0820DBXH"
OUTPUT_DIR = r"F:/liuhaibo/datasets/DHTG/0820DBXH_2"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    detector = Detector(model_type="IS")

    image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    image_names = [
        name for name in os.listdir(INPUT_DIR)
        if name.lower().endswith(image_exts)
    ]
    image_names.sort()

    print(f"共找到 {len(image_names)} 张图片")

    metadata = MetadataCatalog.get(detector.cfg.DATASETS.TRAIN[0])

    for index, image_name in enumerate(image_names, start=1):
        input_path = os.path.join(INPUT_DIR, image_name)
        output_path = os.path.join(OUTPUT_DIR, image_name)

        # print(f"[{index}/{len(image_names)}] 正在推理: {image_name}")

        image = cv2.imread(input_path)
        if image is None:
            print(f"读取失败，跳过: {input_path}")
            continue

        predictions = detector.predictor(image)
        instances = predictions["instances"]

        # print(f"检测到 {len(instances)} 个目标")

        visualizer = Visualizer(
            image[:, :, ::-1],
            metadata=metadata,
            instance_mode=ColorMode.SEGMENTATION
        )

        vis_output = visualizer.draw_instance_predictions(instances.to("cpu"))
        result_image = vis_output.get_image()[:, :, ::-1]

        if cv2.imwrite(output_path, result_image):
            print(f"[{index}/{len(image_names)}-{image_name}] infer ok, save to: {output_path}")
        else:
            print(f"[{index}/{len(image_names)}-{image_name}] 保存失败: {output_path}")

    print("批量推理完成")


if __name__ == "__main__":
    main()