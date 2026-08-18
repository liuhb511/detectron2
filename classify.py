import shutil
import cv2 as cv


data_path = "DATA/DBXH/"
sets = ['train2019', 'val2019', 'test2019']
for image_set in sets:
    image_ids = open((data_path + '%s.txt') % (image_set)).read().strip().split()
    for image_id in image_ids:
        img = cv.imread(data_path + 'images/total2019/%s.jpg' % (image_id))
        json = data_path + 'labelme/total2019/%s.json' % (image_id)
        cv.imwrite((data_path + 'images/%s/%s.jpg') % (image_set, image_id), img)
        cv.imwrite(data_path + 'labelme/%s/%s.jpg' % (image_set, image_id), img)
        shutil.copy(json, data_path + 'labelme/%s/%s.json' % (image_set, image_id))
print("完成")