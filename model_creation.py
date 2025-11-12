import os
import yaml
from ultralytics import YOLO

def write_data_yaml(path='dataset'):
    data_yaml = {
        'train': os.path.abspath(f'{path}/images/train'),
        'val': os.path.abspath(f'{path}/images/val'),
        'nc': 1,
        'names': ['Face']
    }
    with open('data.yaml', 'w') as f:
        yaml.dump(data_yaml, f)

def train_yolo():
    write_data_yaml()
    model = YOLO('yolov8n.pt')
    model.train(data='data.yaml', epochs=7, imgsz=400, batch=15, name='face_detector')

if __name__ == "__main__":
    train_yolo()

