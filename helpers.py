"""数学辅助工具：提供标准化、激活、注意力权重和向量缩放。"""
import math
import numpy as np


# 逐行标准化
class LayerNorm:
    def __init__(self, weight, bias):

        self.weight = weight

        self.bias = bias

    def __call__(self, x):
        """运行该步骤并返回计算结果。"""


        # 算平均值
        mean = x.mean(axis=-1, keepdims=True)



        # 减去平均值
        centered = x - mean



        # 算方差
        variance = (centered * centered).mean(axis=-1, keepdims=True)



        # 缩放一下，避免除零
        normalized = centered / np.sqrt(variance + 1e-5)



        # 加上给定参数
        return normalized * self.weight + self.bias


# 激活函数
class GELU:
    def __call__(self, x):
        """运行该步骤并返回计算结果。"""


        # 先展开
        values = x.reshape(-1)

        activated = []



        divisor = math.sqrt(2.0)

        # 逐个算
        for value in values:

            activated.append(math.erf(float(value) / divisor))



        # 恢复原来的形状
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)



        # 按公式算结果
        return 0.5 * x * (1.0 + erf_values)


# 把分数转成权重
def attention_weights(scores):
    """将每行分数转换成总和为 1 的权重。"""

    # 先减去最大值
    shifted = scores - scores.max(axis=-1, keepdims=True)

    # 计算指数
    values = np.exp(shifted)

    # 每行除以自己的总和
    return values / values.sum(axis=-1, keepdims=True)



# 需要时遮住后面的位置
def causal_mask(scores):
    """需要时遮住后续位置，图片任务默认不使用。"""

    scores = scores.copy()

    for query in range(scores.shape[-2]):

        scores[..., query, query + 1:] = -1e9
    return scores



# 把向量长度变成1
def unit_vector(x):
    """将每一行向量缩放到长度为 1。"""

    # 计算长度
    length = np.sqrt((x * x).sum(axis=-1, keepdims=True))

    # 避免除以0
    return x / np.maximum(length, np.float32(1e-12))
