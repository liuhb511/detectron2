import os

from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
import cv2
import numpy as np


cfg = get_cfg()
cfg.merge_from_file("models/LG+JQ+BG.yaml")
cfg.MODEL.WEIGHTS = r'models/LG+JQ+BG.pth'
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.2
predictor = DefaultPredictor(cfg)


input_dir = 'test_data/resize/'
ouput_dir = 'test_data/resize/result/'
pathList = os.listdir(input_dir)



for name in pathList:
    if name.endswith('.jpg'):

        # 加载图像并进行预测
        image = cv2.imread(input_dir + name)
        outputs = predictor(image)

        classes = outputs["instances"]._fields['pred_classes']
        bboxs = outputs["instances"]._fields['pred_boxes']

        for i in range(len(classes)):
            xyxy_tensor = int(bboxs[i].tensor[0][3])
            cls = int(classes[i])
            cv2.rectangle(image,[int(bboxs[i].tensor[0][0]), int(bboxs[i].tensor[0][1])],[int(bboxs[i].tensor[0][2]), int(bboxs[i].tensor[0][3])],(255,0,0),2)
            # labels = bboxs[i].boxes.cls.cpu()
            print(cls)
            print(xyxy_tensor)
        cv2.imwrite(ouput_dir + name[:-4] + ".png", image)
