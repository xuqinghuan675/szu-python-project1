"""数据准备：从项目目录加载参数、图片和配置。"""
from pathlib import Path
import json
import numpy as np
from preprocess_image import PreprocessImage


ROOT = Path(__file__).resolve().parent



# 读取配置
def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))



# 加载参数
def load_weights():

    config = read_json(ROOT/'config.json')

    with np.load(ROOT/config['weights'], allow_pickle=False) as data:

        return {name: data[name] for name in data.files}



# 读取图片信息
def image_records():
    return read_json(ROOT/'assets/images.json')



# 读取并处理图片
def load_images(paths=None):

    paths = paths or [ROOT/'assets'/r['path'] for r in image_records()]

    prepare = PreprocessImage()

    return np.concatenate([prepare(Path(p)) for p in paths], axis=0)
