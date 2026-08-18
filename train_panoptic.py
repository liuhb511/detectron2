from detectron2 import model_zoo
from detectron2.data.datasets import register_coco_panoptic_separated

register_coco_panoptic_separated("my_dataset_train", {}, "X:/Doo/seg/detectron2-main/DATA/AMQ/train/", "X:/Doo/seg/detectron2-main/DATA/AMQ/train/panoptic_annotations_coco_train", "X:/Doo/seg/detectron2-main/DATA/AMQ/train/panoptic_annotations_coco_train.json", "X:/Doo/seg/detectron2-main/DATA/AMQ/train/annotations_coco_train", "X:/Doo/seg/detectron2-main/DATA/AMQ/train/annotations_coco_train.json")
register_coco_panoptic_separated("my_dataset_valid", {}, "X:/Doo/seg/detectron2-main/DATA/AMQ/valid/", "X:/Doo/seg/detectron2-main/DATA/AMQ/valid/panoptic_annotations_coco_valid", "X:/Doo/seg/detectron2-main/DATA/AMQ/valid/panoptic_annotations_coco_valid.json", "X:/Doo/seg/detectron2-main/DATA/AMQ/valid/annotations_coco_valid", "X:/Doo/seg/detectron2-main/DATA/AMQ/valid/annotations_coco_valid.json")


from detectron2.config import get_cfg
import os
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator

cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml")) #全景分割模型
cfg.DATASETS.TRAIN = ("my_dataset_train_separated",)
cfg.DATASETS.TEST = ("my_dataset_valid_separated",)

cfg.DATALOADER.NUM_WORKERS = 2
cfg.SOLVER.IMS_PER_BATCH = 4
cfg.SOLVER.BASE_LR = 0.0001
cfg.SOLVER.MAX_ITER = 4000
cfg.SOLVER.CHECKPOINT_PERIOD = 1000

cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml")
cfg.MODEL.RPN.BATCH_SIZE_PER_IMAGE = 256
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
cfg.INPUT.MASK_FORMAT = "bitmask"

cfg.TEST.EVAL_PERIOD = 100
cfg.OUTPUT_DIR = '/output/output_panoptic_fpn_R_50_3x' #输出路径

from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator

class CocoTrainer(DefaultTrainer):

  @classmethod
  def build_evaluator(cls, cfg, dataset_name, output_folder=None):

    if output_folder is None:
        os.makedirs("coco_eval", exist_ok=True)
        output_folder = "coco_eval"

    return COCOEvaluator(dataset_name, cfg, False, output_folder)

os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
trainer = CocoTrainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()