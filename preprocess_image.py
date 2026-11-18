import numpy as np
from PIL import Image



# 处理图片大小和颜色
class PreprocessImage:
    def __call__(self, path):
        """运行该步骤并返回计算结果。"""

        # 打开图片
        with Image.open(path) as image:

            # 拿到宽和高
            width, height = image.size

            # 按比例缩放
            if width <= height:

                size = (224, int(224 * height / width))
            else:

                size = (int(224 * width / height), 224)

            # 调整图片大小
            image = image.resize(size, Image.Resampling.BICUBIC)

            # 算左边起点
            left = round((size[0] - 224) / 2)

            # 算上边起点
            top = round((size[1] - 224) / 2)

            # 从中间裁剪
            image = image.crop((left, top, left + 224, top + 224)).convert('RGB')

            return self.to_tensor(image)


    # 转成数组
    def to_tensor(self, image):
        """将裁剪后的图片转换为浮点数组并逐通道标准化。"""

        # 调整通道和数值范围
        pixels = np.array(image, dtype='float32').transpose(2, 0, 1) / np.float32(255)

        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]

        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]

        # 按给定参数标准化
        return ((pixels - mean) / std)[None]
