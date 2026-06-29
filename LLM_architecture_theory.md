# 大语言模型（LLM）架构基础理论

> 提取自 CS336 Assignment 1 (Basics): Building a Transformer LM, Stanford, Spring 2026

---

## 1. Transformer 语言模型总体架构

### 1.1 模型定义

语言模型接收一个批量的整数 token ID 序列（形状为 `(batch_size, sequence_length)`），输出一个归一化的词汇表概率分布（形状为 `(batch_size, sequence_length, vocab_size)`），其中每个位置的预测分布对应**下一个词**。

- **训练时**：用预测的 next-word 分布与真实 next-word 计算交叉熵损失
- **推理时**：取最后一个时间步的 next-word 分布，采样生成下一个 token，追加到输入序列，重复此过程

### 1.2 整体流程

```
Token IDs → Token Embedding → ×N [Transformer Block] → Final RMSNorm → LM Head (Linear) → Softmax → Probabilities
```

具体步骤：
1. **Token Embedding**：将 token ID 序列映射为稠密向量序列（形状 `(batch_size, sequence_length, d_model)`）
2. **Transformer Blocks**：经过 `num_layers` 个结构相同的 Transformer Block 处理
3. **Final RMSNorm**：对最后一个 Block 的输出进行 RMS 归一化
4. **LM Head**：通过一个可学习的线性投影（输出嵌入）生成 next-token logits（形状 `(batch_size, sequence_length, vocab_size)`）

---

## 2. 基础构建模块
![img_2.png](img_2.png)

### 2.1 线性层（Linear）

无偏置的线性变换，遵循现代 LLM 惯例：

$$ y = W x $$

其中 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$。

**参数初始化**：$\mathcal{N}(\mu=0, \sigma^2 = \frac{2}{d_{\text{in}} + d_{\text{out}}})$，在 $[-3\sigma, 3\sigma]$ 范围内截断。

### 2.2 嵌入层（Embedding）

将整数 token ID 映射到 $d_{\text{model}}$ 维向量空间。本质是从形状为 `(vocab_size, d_model)` 的嵌入矩阵中按索引查找。

**参数初始化**：$\mathcal{N}(\mu=0, \sigma^2 = 1)$，在 $[-3, 3]$ 范围内截断。

---

## 3. Pre-Norm Transformer Block

### 3.1 Pre-Norm vs Post-Norm

标准的 decoder-only Transformer 由 `num_layers` 个结构相同的 Block 堆叠而成。每个 Block 包含两个子层：
- **多头自注意力（Multi-Head Self-Attention）**
- **位置级前馈网络（Position-Wise Feed-Forward Network）**

**Post-Norm**（原始 Transformer 论文）：
$$
\begin{aligned}
z &= \text{RMSNorm}(x + \text{MultiHeadSelfAttention}(x)) \\
y &= \text{RMSNorm}(z + \text{FFN}(z))
\end{aligned}
$$

**Pre-Norm**（现代 LLM 标准，如 GPT-3、LLaMA、PaLM）：
$$
\begin{aligned}
z &= x + \text{MultiHeadSelfAttention}(\text{RMSNorm}(x)) \\
y &= z + \text{FFN}(\text{RMSNorm}(z))
\end{aligned}
$$

**Pre-Norm 的直觉**：存在一条从输入嵌入到最终输出的、无归一化的"干净残差流"，有助于改善梯度流动。这是现代语言模型（GPT-3、LLaMA、PaLM 等）的标准做法。

### 3.2 RMSNorm（均方根层归一化）

放弃原始 Transformer 的 LayerNorm，改用 RMSNorm（LLaMA 采用）。给定激活向量 $a \in \mathbb{R}^{d_{\text{model}}}$：

$$
\text{RMSNorm}(a_i) = \frac{a_i}{\text{RMS}(a)} \cdot g_i
$$

其中：

$$
\text{RMS}(a) = \sqrt{\frac{1}{d_{\text{model}}}\sum_{i=1}^{d_{\text{model}}} a_i^2 + \epsilon}
$$

- $g_i$：可学习的增益参数（共 $d_{\text{model}}$ 个）
- $\epsilon$：数值稳定性超参数，通常固定为 $10^{-5}$

**实现注意事项**：在计算平方前应将输入上转为 `float32`，防止溢出。

---

## 4. 注意力机制

### 4.1 缩放点积注意力（Scaled Dot-Product Attention）

数学定义：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

其中 $Q \in \mathbb{R}^{n \times d_k}$，$K \in \mathbb{R}^{m \times d_k}$，$V \in \mathbb{R}^{m \times d_v}$。

**缩放因子 $\sqrt{d_k}$**：防止点积值过大导致 softmax 进入梯度极小的饱和区。

**Softmax 数值稳定性**：
$$
\operatorname{softmax}(v)_i = \frac{\exp(v_i)}{\sum_{j=1}^{n} \exp(v_j)}
$$

通过减去最大值防止溢出：
$$
\operatorname{stable\_softmax}(v)_i = \frac{\exp(v_i - \max(v))}{\sum_{j=1}^{n} \exp(v_j - \max(v))}
$$

**注意力掩码（Masking）**：给定布尔掩码 $M \in \{\text{True}, \text{False}\}^{n \times m}$，True 表示允许注意力流动。计算时将掩码为 False 位置的 pre-softmax 值置为 $-\infty$，使 softmax 后对应的注意力概率为 0。

### 4.2 因果多头自注意力（Causal Multi-Head Self-Attention）

**多头注意力**：
$$
\begin{aligned}
\text{MultiHead}(Q, K, V) &= \text{Concat}(\text{head}_1, \ldots, \text{head}_h) \\
\text{head}_i &= \text{Attention}(Q_i, K_i, V_i)
\end{aligned}
$$

**自注意力版本**：
$$
\text{MultiHeadSelfAttention}(x) = W_O \cdot \text{MultiHead}(W_Q x, W_K x, W_V x)
$$

可学习参数：
- $W_Q \in \mathbb{R}^{h d_k \times d_{\text{model}}}$
- $W_K \in \mathbb{R}^{h d_k \times d_{\text{model}}}$
- $W_V \in \mathbb{R}^{h d_v \times d_{\text{model}}}$
- $W_O \in \mathbb{R}^{d_{\text{model}} \times h d_v}$

按照原始 Transformer 论文，设 $d_k = d_v = \frac{d_{\text{model}}}{h}$。

**因果掩码（Causal Mask）**：防止模型在预测位置 $i$ 时关注位置 $j > i$ 的 token，避免"看到未来"。训练时可利用因果掩码一次性计算所有位置的预测（而非逐个前缀运行），极大提高效率。

---

## 5. 位置编码：RoPE（旋转位置嵌入）

### 5.1 核心思想

对于位置 $i$ 的 query token $q^{(i)} = W_Q x^{(i)} \in \mathbb{R}^d$，应用逐对旋转矩阵 $R_i$：

$$
q'^{(i)} = R_i q^{(i)}
$$

### 5.2 旋转矩阵

$R_i$ 是一个块对角矩阵，大小为 $d \times d$，每个 $2 \times 2$ 块 $R_i^k$ 将嵌入元素对 $(q_{2k-1}, q_{2k})$ 作为 2D 向量旋转角度 $\theta_{i,k}$：

$$
R_i^k = \begin{pmatrix}
\cos(\theta_{i,k}) & \sin(\theta_{i,k}) \\
-\sin(\theta_{i,k}) & \cos(\theta_{i,k})
\end{pmatrix}
$$

其中 $\theta_{i,k} = \frac{i}{\Theta^{(2k-2)/d}}$，$\Theta$ 为常数（典型值 10000）。

### 5.3 特性

- RoPE 对 query 和 key 向量应用旋转，对 value 向量不应用
- 每个注意力头独立应用相同的 RoPE 旋转
- 仅关心序列内 token 的**相对**旋转信息
- 无任何可学习参数
- 可预计算 sin/cos 值作为缓冲区（`register_buffer(persistent=False)`），跨层和批次复用

---

## 6. 前馈网络：SwiGLU

### 6.1 SiLU/Swish 激活函数

$$
\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

- 类似 ReLU，但在零点处**平滑**，有助于梯度流动

### 6.2 门控线性单元（GLU）

原始 GLU 定义：
$$
\text{GLU}(x, W_1, W_2) = \sigma(W_1 x) \odot W_2 x
$$

其中 $\odot$ 表示逐元素乘法。GLU 通过提供一条**线性梯度路径**，缓解深层架构的梯度消失问题，同时保持非线性能力。

### 6.3 SwiGLU

将 SiLU 与 GLU 结合：
$$
\text{FFN}(x) = \text{SwiGLU}(x, W_1, W_2, W_3) = W_2 \left(\text{SiLU}(W_1 x) \odot W_3 x\right)
$$

参数维度：
- $W_1, W_3 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$
- $W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$
- 标准设定：$d_{\text{ff}} = \frac{8}{3} d_{\text{model}}$，并取整到最接近的 64 的倍数（利用 GPU 硬件特性）

**无偏置**：遵循 PaLM 和 LLaMA 等现代 LLM 惯例，省略线性层中的偏置项。

---

## 7. 损失函数与优化器

### 7.1 交叉熵损失

给定长度为 $m+1$ 的序列 $x$，模型定义概率分布 $p_\theta(x_{i+1} | x_{1:i})$。Transformer 为每个位置 $i$ 输出 logits $o_i \in \mathbb{R}^{\mathrm{vocab\_size}}$：

$$
p(x_{i+1} | x_{1:i}) = \operatorname{softmax}(o_i)[x_{i+1}] = \frac{\exp(o_i[x_{i+1}])}{\sum_{a=1}^{\mathrm{vocab\_size}} \exp(o_i[a])}
$$

经验损失（对数据集 $D$）：
$$
\ell(\theta; D) = \frac{1}{|D| \cdot m} \sum_{x \in D} \sum_{i=1}^{m} -\log p_\theta(x_{i+1} | x_{1:i})
$$

**关键**：一次前向传播即可同时得到所有位置的预测 $p_\theta(x_{i+1}|x_{1:i})$（对于 $i=1,\ldots,m$）。

**数值稳定性**：
- 计算 $\log \text{softmax}(o)$ 时，先减去 $\max(o)$
- 利用 $\log \text{softmax}(o_i)[t] = o_i[t] - \log \sum \exp(o_i - \max(o_i)) - \max(o_i)$ 简化计算

### 7.2 困惑度（Perplexity）

对长度为 $m$ 的序列：
$$
\text{perplexity} = \exp\left(\frac{1}{m} \sum_{i=1}^{m} \ell_i\right)
$$

### 7.3 AdamW 优化器

AdamW 是 Adam 的改进版，将**权重衰减**与梯度更新解耦（算法 2, Loshchilov & Hutter, 2019）。

**算法流程**（$\theta$：可学习参数；$g$：梯度）：

1. 计算偏差修正的学习率：$\alpha_t \leftarrow \alpha \frac{\sqrt{1 - \beta_2^t}}{1 - \beta_1^t}$
2. 应用权重衰减：$\theta \leftarrow \theta - \alpha \lambda \theta$
3. 更新一阶矩估计：$m \leftarrow \beta_1 m + (1 - \beta_1) g$
4. 更新二阶矩估计：$v \leftarrow \beta_2 v + (1 - \beta_2) g^2$
5. 应用矩调整的权重更新：$\theta \leftarrow \theta - \alpha_t \frac{m}{\sqrt{v} + \epsilon}$

**典型超参数**：
- $(\beta_1, \beta_2) = (0.9, 0.999)$（传统设置）或 $(0.9, 0.95)$（LLaMA、GPT-3）
- $\epsilon = 10^{-8}$
- 权重衰减系数 $\lambda$

**内存开销**：AdamW 为每个参数存储两个矩估计（$m$ 和 $v$），额外内存约为参数量的 2 倍。

### 7.4 学习率调度：余弦退火 + Warmup

$$
\alpha_t = \begin{cases}
\frac{t}{T_w} \cdot \alpha_{\max} & \text{if } t < T_w \quad \text{(Warm-up 阶段)} \\
\alpha_{\min} + \frac{1}{2}\left(1 + \cos\left(\frac{t - T_w}{T_c - T_w} \cdot \pi\right)\right) \cdot (\alpha_{\max} - \alpha_{\min}) & \text{if } T_w \leq t \leq T_c \quad \text{(余弦退火)} \\
\alpha_{\min} & \text{if } t > T_c \quad \text{(退火后)}
\end{cases}
$$

### 7.5 梯度裁剪

为防止训练不稳定（梯度爆炸），限制梯度的 $\ell_2$ 范数不超过最大值 $M$：

$$
g \leftarrow \begin{cases}
g & \text{if } \|g\|_2 \leq M \\
g \cdot \frac{M}{\|g\|_2 + \epsilon} & \text{otherwise}
\end{cases}
$$

其中 $\epsilon \approx 10^{-6}$，裁剪后的梯度范数略低于 $M$。

---

## 8. 文本生成（Decoding）

### 8.1 自回归生成

每一步从模型获取序列最后位置的 next-token 概率分布，采样一个 token，追加到输入序列：

$$
\begin{aligned}
P(x_{t+1} = i \mid x_{1:t}) &= \frac{\exp(v_i)}{\sum_{j} \exp(v_j)}, \\
v &= \operatorname{TransformerLM}(x_{1:t})_t \in \mathbb{R}^{\mathrm{vocab\_size}}
\end{aligned}
$$

重复直到生成结束标记（如 `<|endoftext|>`）或达到最大长度。

### 8.2 温度缩放（Temperature Scaling）

引入温度参数 $\tau$ 控制分布平滑度：

$$
\operatorname{softmax}(v, \tau)_i = \frac{\exp(v_i / \tau)}{\sum_{j} \exp(v_j / \tau)}
$$

- $\tau \to 0$：分布退化为 one-hot（贪心解码）
- $\tau = 1$：标准 softmax
- $\tau \to \infty$：趋于均匀分布

### 8.3 Top-p（Nucleus）采样

截断低概率 token，仅从累积概率达到阈值 $p$ 的最小 token 集合 $V(p)$ 中采样：

$$
P(x_{t+1}=i | q) = \begin{cases}
\frac{q_i}{\sum_{j \in V(p)} q_j} & \text{if } i \in V(p) \\
0 & \text{otherwise}
\end{cases}
$$

其中 $V(p)$ 是满足 $\sum_{j \in V(p)} q_j \geq p$ 的最小索引集合。

---

## 9. 计算资源统计（FLOPs Accounting）

### 9.1 矩阵乘法 FLOPs 规则

对 $A \in \mathbb{R}^{m \times n}$ 和 $B \in \mathbb{R}^{n \times p}$，$AB$ 需要 $2mnp$ 次 FLOPs。
- 每个元素 $(AB)[i,j] = A[i,:] \cdot B[:,j]$ 需要 $n$ 次乘法和 $n$ 次加法（$2n$ FLOPs）
- 共 $m \times p$ 个元素

### 9.2 Transformer 中的主要矩阵乘法

Transformer 前向传播中绝大多数 FLOPs 来自矩阵乘法。需统计的矩阵乘法包括：
- 嵌入查找
- 每个 Block 中的 Q/K/V 投影、注意力计算（$QK^T$）、加权值求和、Output 投影
- 每个 Block 中的 SwiGLU 前馈网络（三个线性变换）
- 最终 RMSNorm 和 LM Head

### 9.3 模型 FLOPs 利用率（MFU）

$$
\text{MFU} = \frac{\text{观测吞吐量 (tokens/s)}}{\text{硬件理论峰值 FLOP 吞吐量}}
$$

反向传播的 FLOPs 通常约为前向传播的 **2 倍**。

---

## 10. 补充：Batch 维度和 Einsum 符号

### 10.1 批处理维度

PyTorch 操作支持额外的"batch-like"维度（放在张量形状的最前面）：
- `batch` 维度：批次中每个元素应用相同的前向操作
- `sequence` 维度：位置级操作（如 RMSNorm、前馈网络）
- `heads` 维度：多头注意力中各头独立操作

### 10.2 数学符号约定

- **行向量**（PyTorch/NumPy 默认，行主序内存）：$y = xW^T$，批处理维度放在最外层
- **列向量**（线性代数标准，本文采用）：$y = Wx$
- 使用 `einsum` 可自动处理维度排列，避免手动 `view/reshape/transpose`

### 10.3 Einsum 优势

- **自文档化**：清晰标注输入/输出张量各维度的含义
- **灵活性**：自动处理任意数量的批处理维度
- **健壮性**：避免手动变形带来的形状错误

---

## 参考论文

| 组件 | 关键论文 |
|------|---------|
| Transformer 架构 | Vaswani et al., "Attention is All You Need", NeurIPS 2017 |
| Pre-Norm Transformer | Nguyen & Salazar (2019), Xiong et al., ICML 2020 |
| RMSNorm | Zhang & Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019 |
| RoPE | Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021 |
| SwiGLU | Shazeer, "GLU Variants Improve Transformer", 2020 |
| GLU | Dauphin et al., "Language Modeling with Gated Convolutional Networks", 2017 |
| SiLU/Swish | Hendrycks & Gimpel (2016), Elfwing et al. (2017) |
| Adam | Kingma & Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015 |
| AdamW | Loshchilov & Hutter, "Decoupled Weight Decay Regularization", ICLR 2019 |
| Top-p Sampling | Holtzman et al., "The Curious Case of Neural Text Degeneration", ICLR 2020 |
| NoPE | Kazemnejad et al., "The Impact of Positional Encoding on Length Generalization in Transformers", NeurIPS 2023 |
| BPE | Sennrich et al., "Neural Machine Translation of Rare Words with Subword Units", ACL 2016 |
