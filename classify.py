import shutil
import cv2 as cv
import os

data_path = "DATA/DHTG/"
sets = ['train2019', 'val2019', 'test2019']

for image_set in sets:
    os.makedirs(os.path.join(data_path, 'images', image_set), exist_ok=True)
    os.makedirs(os.path.join(data_path, 'labelme', image_set), exist_ok=True)

    image_ids = open((data_path + '%s.txt') % image_set).read().strip().split()

    for image_id in image_ids:
        jpg_path = data_path + 'images/total2019/%s.jpg' % image_id
        png_path = data_path + 'images/total2019/%s.png' % image_id

        if os.path.exists(jpg_path):
            img_path = jpg_path
            ext = '.jpg'
        elif os.path.exists(png_path):
            img_path = png_path
            ext = '.png'
        else:
            print("未找到图片:", image_id)
            continue

        img = cv.imread(img_path)
        json_path = data_path + 'labelme/total2019/%s.json' % image_id

        cv.imwrite(data_path + 'images/%s/%s%s' % (image_set, image_id, ext), img)
        cv.imwrite(data_path + 'labelme/%s/%s%s' % (image_set, image_id, ext), img)
        shutil.copy(json_path, data_path + 'labelme/%s/%s.json' % (image_set, image_id))

print("完成")