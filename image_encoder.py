"""图片编码器：将输入图片逐步转换为用于比较的数字向量。"""
import numpy as np
from helpers import LayerNorm, GELU, attention_weights, causal_mask, unit_vector


# 多头注意力让每个图片位置参考其他位置的信息。
class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']
        self.qkv_bias = weights[prefix + '.in_proj_bias']
        self.out_weight = weights[prefix + '.out_proj.weight']
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads

    # 把数据分成几个头
    def split_heads(self, x):
        """第二题：将每行数字分给多个头，同时保持图片位置的顺序。"""

        batch_size, num_tokens, _ = x.shape
        x = x.reshape(batch_size, num_tokens, self.heads, self.head_dim)
        x = x.transpose(0, 2, 1, 3)
        return x

    def __call__(self, x, causal=False):

        # 算出三组数据
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q = self.split_heads(qkv[:, :, :self.width])
        k = self.split_heads(qkv[:, :, self.width:2*self.width])
        v = self.split_heads(qkv[:, :, 2*self.width:])



        # 算注意力分数
        scale = np.sqrt(np.float32(self.head_dim))
        scores = (q @ k.swapaxes(-2, -1)) / scale


        if causal:
            scores = causal_mask(scores)
        # 分数转成权重
        coefficients = attention_weights(scores)


        # 加权后把几个头合起来
        context = coefficients @ v
        batch_size, num_tokens, _ = x.shape
        merged = context.transpose(0, 2, 1, 3)
        merged = merged.reshape(batch_size, num_tokens, self.width)


        return merged @ self.out_weight.T + self.out_bias


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'], weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'], weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix+'.attn', heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):

        # 注意力和残差相加
        update = self.attention(self.norm1(x), causal=causal)


        residual = x + update


        # 再经过两层计算
        u = self.norm2(residual)



        hidden = self.gelu(u @ self.fc1_weight.T + self.fc1_bias)
        mlp_update = hidden @ self.fc2_weight.T + self.fc2_bias
        return residual + mlp_update


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = [TransformerBlock(weights, 'visual.transformer.resblocks.' + str(i), 12)
                       for i in range(12)]
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']

    # 第一题：按从左到右、从上到下的顺序切分图片。
    def patchify(self, images):
        """第一题：把每张图片切为 49 块，每块展开为 3072 个数字。"""


        batch_size = images.shape[0]
        # 分块并排好顺序
        grid = images.reshape(batch_size, 3, 7, 32, 7, 32)
        grid = grid.transpose(0, 2, 4, 1, 3, 5)
        return grid.reshape(batch_size, 49, 3072)

    def embed(self, images):
        # 图片分块，再加上位置信息
        patches = self.patchify(images)


        patch_tokens = patches @ self.patch_weight.T


        cls = np.tile(self.cls, (images.shape[0], 1, 1))


        tokens = np.concatenate([cls, patch_tokens], axis=1)
        return tokens + self.position

    def encode_tokens(self, images):
        """准备输入，依次运行 12 个处理模块。"""
        x = self.pre_norm(self.embed(images))
        # 按顺序经过每个模块
        for block in self.blocks:
            x = block(x)
        return x

    def __call__(self, images):
        """运行该步骤并返回计算结果。"""
        tokens = self.encode_tokens(images)


        # 取第一行，算出最终结果
        cls_token = self.post_norm(tokens[:, 0, :])
        output = cls_token @ self.projection

        # 最后做归一化
        return unit_vector(output)
