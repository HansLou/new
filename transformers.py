"""
Transformers Attention（注意力机制）计算方式完全图解
====================================================

本脚本用【纯 Python 标准库】从零实现 Transformer 的 Attention 计算全流程，
不依赖 numpy / torch —— 每一次矩阵乘法、每一次 softmax 都是显式的循环，
读者可以看清每一个数字是怎么来的。
（若环境中恰好安装了 PyTorch，最后一节会自动与官方实现做数值对齐验证）

核心公式（出自论文《Attention Is All You Need》, 2017）：

    Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k + mask ) · V

一句话理解：
    句子里每个 token 同时扮演三个角色——
      Q（Query 查询）  ：「我想找什么样的信息？」
      K（Key   键）    ：「我能被什么样的查询找到？」
      V（Value 值）    ：「一旦被注意到，我实际交付什么内容？」
    用 Q 和所有 K 做点积打分 → softmax 归一化成权重 → 按权重把所有 V 加权求和，
    就得到了每个 token 融合了上下文信息的新表示。

脚本结构（建议按顺序阅读/运行）：
    Part 0  直觉建立：从"数据库硬检索"到"注意力软检索"
    Part 1  单头 Attention 逐步拆解：
            Q/K/V 投影 → Q·Kᵀ 打分 → /√d_k 缩放 → causal 掩码 → softmax → 加权求和 V
    Part 2  多头注意力 Multi-Head Attention：拆头 → 各头并行计算 → 拼接 → 输出投影
    Part 3  掩码大全：padding mask / causal mask / 二者叠加（batch 训练必备）
    Part 4  KV Cache：大模型推理加速的核心原理（prefill / decode 两阶段）
    Part 5  （可选）与 PyTorch 官方 F.scaled_dot_product_attention 数值对齐验证
    Part 6  位置编码：APE / Sinusoidal / RoPE 三种主流方案图解与对比
    Part 7  交叉注意力 Cross-Attention：Q 与 K/V 不同源（翻译场景演示）
    Part 8  完整 Transformer Block：RMSNorm / SwiGLU / Pre-Norm 残差总装
    Part 9  训练与推理：交叉熵 loss / teacher forcing / 采样策略

运行方式: python transformers_attention_demo.py
"""

import math


# =============================================================================
# 一、通用小工具：打印排版（让矩阵输出对齐、可读）
# =============================================================================
def section(title: str):
    """打印分节标题"""
    print("\n" + "=" * 74)
    print(f"  {title}")
    print("=" * 74)


def step(title: str):
    """打印小步骤标题"""
    print(f"\n  ---- {title} ----")


def disp_w(s: str) -> int:
    """计算字符串在终端里的"显示宽度"：中日韩字符占 2 列，其余占 1 列。
    只有按显示宽度补空格，中文表格才能对齐。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)


def pad_l(s: str, width: int) -> str:
    """按显示宽度【左】对齐（用于行标签）"""
    return s + " " * max(0, width - disp_w(s))


def pad_r(s: str, width: int) -> str:
    """按显示宽度【右】对齐（用于数字/列标签）"""
    return " " * max(0, width - disp_w(s)) + s


def fmt(v: float, width: int = 9, decimals: int = 3) -> str:
    """格式化单个数字；-inf（被掩码禁止的位置）原样显示，一眼可辨"""
    if v == float("-inf"):
        return pad_r("-inf", width)
    return pad_r(f"{v:.{decimals}f}", width)


def print_matrix(M, title=None, row_labels=None, col_labels=None,
                 decimals=3, indent="    "):
    """漂亮地打印一个二维矩阵（嵌套 list）。
    M          : 二维列表
    row_labels : 每行的标签（通常是"查询方"token 名）
    col_labels : 每列的标签（通常是"被查方"token 名）
    """
    if title:
        print(f"{indent}{title}:")
    cell_w = 9
    # 先打印列头（留出行标签的宽度）
    if col_labels:
        print(indent + " " * 12 + "".join(pad_r(c, cell_w) for c in col_labels))
    for i, row in enumerate(M):
        label = row_labels[i] if row_labels else f"[{i}]"
        cells = "".join(fmt(v, cell_w, decimals) for v in row)
        print(f"{indent}{pad_l(label, 10)} {cells}")


# =============================================================================
# 二、线性代数工具：纯 Python 手写矩阵运算（核心！每一步都看得见）
# =============================================================================
def matmul(A, B):
    """矩阵乘法 C = A · B                      （对应 numpy 的 A @ B）
    A: (m×n)，B: (n×p) → C: (m×p)
    定义：C[i][j] = Σ_k  A[i][k] * B[k][j]
          即 C 的第 i 行第 j 列 = A 的第 i 行 与 B 的第 j 列 的点积。
    Transformer 里所有的 "×W_q / Q·Kᵀ / weights·V" 底层都是这一个函数。"""
    m, n, p = len(A), len(B), len(B[0])
    C = [[0.0] * p for _ in range(m)]
    for i in range(m):          # 遍历 A 的每一行
        for j in range(p):      # 遍历 B 的每一列
            s = 0.0
            for k in range(n):  # 行与列逐元素相乘再累加（点积）
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


def transpose(A):
    """转置 Aᵀ：A[i][j] → 结果[j][i]。
    Q·Kᵀ 中 K 转置后，"K 的第 j 个 token 的键向量"正好变成第 j 列，
    才能和 Q 的每一行做点积。"""
    return [list(col) for col in zip(*A)]


def add(A, B):
    """矩阵逐元素相加（用于把 mask 加到得分矩阵上：0=可见，-inf=禁止）"""
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def scale_matrix(A, c):
    """矩阵整体乘标量（用于 /√d_k 缩放）"""
    return [[v * c for v in row] for row in A]


# =============================================================================
# 三、Attention 核心组件：softmax / 掩码 / 拆头拼头 / 总装
# =============================================================================
def softmax(scores):
    """数值稳定的 softmax：把一组任意实数得分 → 一组和为 1 的正权重。

    公式：softmax(s_i) = exp(s_i) / Σ_j exp(s_j)

    【为什么要减去 max？】若得分很大（如 1000），exp(1000) 会直接溢出成 inf。
    先给每个得分减去该行的最大值 m，分子分母同除 exp(m)，数学结果完全不变，
    但最大的指数变成 exp(0)=1，永远不会溢出。这是所有深度学习框架的标准做法。

    【-inf 的妙用】exp(-inf - m) = exp(-inf) = 0 —— 被 mask 成 -inf 的位置
    softmax 之后权重自动精确等于 0，这就是"掩码"的实现原理。"""
    m = max(scores)                                  # 该行最大得分（用于数值稳定）
    exps = [math.exp(s - m) for s in scores]         # 指数化（-inf → 0）
    total = sum(exps)                                # 归一化分母
    return [e / total for e in exps]                 # 每个值 ∈ (0,1)，且和为 1


def causal_mask(L, S):
    """因果掩码（causal / look-ahead mask）—— Decoder 自回归生成专用。

    规则：第 i 个 token（查询方）只允许看见第 j ≤ i 个 token（被查方），
    即"只能看过去和现在，不能偷看未来"。
    为什么必须这样？训练时整句话一次性输入，若不遮挡未来词，
    模型预测第 i 个词时直接"抄"到了第 i+1 个词的答案（信息泄漏），
    训练看似 loss 很低，实际生成能力为零。

    返回 (L×S) 矩阵：可见位置 = 0.0（加 0 不影响得分），禁止位置 = -inf。"""
    return [[0.0 if j <= i else float("-inf") for j in range(S)]
            for i in range(L)]


def padding_mask(valid_len, L, S):
    """键填充掩码（key padding mask）—— batch 训练必备。

    一个 batch 里句子长短不一，短句要用 <pad> 填充到统一长度。
    <pad> 不是真实语义，若不遮挡，真实 token 的注意力会"漏"到 pad 上，
    污染表示。规则：只有前 valid_len 个【列】（被查方）可见，其后全部 -inf。

    与 causal_mask 的关键区别：
      causal  是【逐行不同】的 —— 第 i 行只许看前 i 列（行号决定可见范围）
      padding 是【所有行相同】的 —— 谁都看不到 <pad> 列（列号决定可见范围）
      因为 <pad> 出现在键/值的位置上，对任何查询方都同样无效。

    valid_len : 这句话的有效长度（其后都是 <pad>）
    L         : 查询方序列长度（行数）
    S         : 键/值序列长度（列数，即统一填充后的长度）
    返回 (L×S) 矩阵：0=可见，-inf=禁止。"""
    return [[0.0 if j < valid_len else float("-inf") for j in range(S)]
            for _ in range(L)]


def combine_masks(*masks):
    """叠加多个掩码：任一掩码禁止 → 最终禁止。
    实现上对同一位置取 min（0 与 -inf 取 min 得 -inf）。"""
    L, S = len(masks[0]), len(masks[0][0])
    return [[min(m[i][j] for m in masks) for j in range(S)] for i in range(L)]


def split_heads(M, n_heads):
    """拆多头：(L, d_model) → n_heads 个 (L, d_head) 子矩阵。

    关键认知：拆头【不做任何新计算】，只是把最后一维（特征维）均分成
    n_heads 段，每段 d_head = d_model / n_heads 维。
    直观理解：d_model=512、8 个头，相当于把 512 维的"大空间"
    切成 8 个 64 维的"小房间"，每个头在自己的小房间里独立做注意力，
    从而能并行捕捉多种不同的关注模式（语法/位置/句首/共指……）。"""
    L, d = len(M), len(M[0])
    d_head = d // n_heads
    # 取每个向量的第 [h*d_head : (h+1)*d_head] 切片，聚成第 h 个头的矩阵
    return [[row[h * d_head:(h + 1) * d_head] for row in M]
            for h in range(n_heads)]


def concat_heads(head_outputs):
    """拼多头：n_heads 个 (L, d_head) → 一个 (L, d_model)。
    就是把每个头的结果沿特征维首尾拼接，同样没有任何计算。"""
    return [sum((head[i] for head in head_outputs), [])  # 列表拼接
            for i in range(len(head_outputs[0]))]


def attention(Q, K, V, mask=None):
    """缩放点积注意力（Scaled Dot-Product Attention）—— 工程封装版。

    这是整个 Transformer 最核心的 6 行计算：
        scores  = Q·Kᵀ / √d_k (+ mask)   打分：我和每个 token 有多相关？
        weights = softmax(scores)          归一化：把得分变成和为 1 的权重
        output  = weights·V                取值：按权重混合所有 token 的 V

    参数：
        Q    : (L, d_k)  L 个查询向量（"我想找什么"）
        K    : (S, d_k)  S 个键向量（"我的检索标签"）—— L 和 S 可以不同（交叉注意力）
        V    : (S, d_v)  S 个值向量（"我实际携带的信息"）
        mask : (L, S) 可选。0=可见，-inf=禁止（causal/padding 掩码）
    返回：
        (weights (L,S), output (L,d_v))    权重矩阵常用于可视化"模型在看哪里"
    """
    d_k = len(Q[0])                                  # 查询/键向量维度
    # ① 打分：Q 的第 i 行与 K 的第 j 行点积 → 第 i 个 token 对第 j 个 token 的相关性
    scores = matmul(Q, transpose(K))
    # ② 缩放：除以 √d_k（原因见 demo_single_head_attention 的 Step 3 详解）
    scores = scale_matrix(scores, 1.0 / math.sqrt(d_k))
    # ③ 掩码：把禁止位置加上 -inf（softmax 后自动变 0 权重）
    if mask is not None:
        scores = add(scores, mask)
    # ④ 归一化：每一行得分 → 一组概率分布（该行所有权重之和 = 1）
    weights = [softmax(row) for row in scores]
    # ⑤ 取值：每个查询的输出 = 所有 V 向量的加权和
    output = matmul(weights, V)
    return weights, output


# =============================================================================
# 四、演示用的全局数据（Part 1 / 2 / 4 共用同一套权重，方便对照）
# =============================================================================
# 演示句子："我爱机器学习" —— 4 个 token
TOKENS = ["我", "爱", "机器", "学习"]
SEQ_LEN = len(TOKENS)      # L = 4
D_MODEL = 4                # 模型维度 d_model（真实模型是 4096 级别，这里取 4 方便手算）

# 输入 X：(L × d_model)，每行是一个 token 的词向量。
# 这里故意用 one-hot（第 i 个 token = 单位向量 e_i），
# 好处：X·W 的结果就是"从 W 里取第 i 行"，读者可以逐行核对！
X = [[1, 0, 0, 0],      # "我"
     [0, 1, 0, 0],      # "爱"
     [0, 0, 1, 0],      # "机器"
     [0, 0, 0, 1]]      # "学习"

# 三个可学习的投影矩阵（真实模型中由梯度下降学出来，这里手工设计，
# 让"每个词该关注谁"呈现出清晰的语法模式，便于讲解）。
# 语义设定（W_Q 的第 i 行 = 第 i 个 token 的查询方向）：
#   "我"   → 沿第 0 维找信息      "爱"   → 沿第 0 维找信息（找主语）
#   "机器" → 沿第 1 维找信息（找动词） "学习" → 第 0、1 维都要（找主语+动词）
W_Q = [[2, 0, 0, 0],    # "我"  的查询模板
       [2, 0, 0, 0],    # "爱"  的查询模板
       [0, 2, 0, 0],    # "机器"的查询模板
       [1, 1, 0, 0]]    # "学习"的查询模板

# W_K 的第 j 行 = 第 j 个 token 的"键"：声明自己身上有什么标签可供检索。
#   "我"亮出第 0 维标签，"爱"亮出第 1 维，"机器"第 2 维，"学习"第 3 维。
W_K = [[2, 0, 0, 0],
       [0, 2, 0, 0],
       [0, 0, 2, 0],
       [0, 0, 0, 2]]

# W_V 取单位阵：V = X，即每个 token 的"值"就是它自己的 one-hot。
# 好处：最终 output 的每一行在数值上【正好等于注意力权重那一行】，
# 读者可以立刻肉眼验证 "输出 = 权重加权的 V" 这句话。
W_V = [[1, 0, 0, 0],
       [0, 1, 0, 0],
       [0, 0, 1, 0],
       [0, 0, 0, 1]]


# =============================================================================
# Part 0. 直觉建立：从"数据库检索"到"注意力软检索"
# =============================================================================
def demo_intuition():
    section("Part 0. 直觉：Attention 是一次『软』数据库检索")
    print("""
  【传统数据库检索 —— 硬匹配】
    query  = "作者=鲁迅"          （我要找什么）
    keys   = 每条记录的索引字段    （我能被怎样找到）
    values = 记录的实际内容        （找到后交付什么）
    结果：只返回【唯一一条】精确匹配 key 的 value，其余全部丢弃。

  【Attention 检索 —— 软匹配】
    Q = query 的向量化：每个 token 都发一份"我想找什么"
    K = key   的向量化：每个 token 都亮一份"我能被怎样找到"
    V = value 的向量化：每个 token 都备一份"被选中后交付的内容"
    结果：Q 和【所有】K 算相似度 → softmax 变成权重 → 返回【所有】V 的加权平均。
    没有任何一个 token 被彻底丢弃（权重可能很小但非零），因此：
      · 可微 → 能用梯度下降端到端训练
      · 软性 → "机器"可以 70% 关注"爱"、20% 关注"我"、10% 关注其他

  【为什么叫"自"注意力 self-attention？】
    因为 Q、K、V 三者都由【同一句话自己】线性变换而来（X·W_Q / X·W_K / X·W_V），
    句子内部 token 互相"对视"，交换信息，无需任何外部数据。

  【核心公式逐项拆解】
    Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k + mask ) · V

      Q·Kᵀ    每个 token 的查询与所有 token 的键做点积 → (L×L) 相关性得分矩阵
               （点积越大 = 两个向量方向越"对齐" = 越相关）
      /√d_k   缩放。点积的方差随维度 d_k 线性增长，不缩放的话 softmax 会饱和
      +mask   掩码。把"不允许看"的位置填 -inf，softmax 后权重精确为 0
      softmax 按行归一化。每一行变成一组和为 1 的注意力权重（概率分布）
      ·V      加权求和。用权重把所有 token 的值向量混合 → 每个位置的新表示

  【数据流全景图】
                        输入 X (L × d_model)      ← 一句话 L 个 token
                       ┌─────┼─────┐
                  ×W_Q │  ×W_K │  ×W_V │          ← 三个可学习的线性投影
                       ▼       ▼       ▼
                       Q       K       V           (L × d_k)
                       │       │       │
                       └──┐    │       │
                          ▼    │       │
                       Q·Kᵀ → /√d_k → +mask → softmax ──► weights (L×L)
                          │                              │
                          └──────────► · V ◄─────────────┘
                                          │
                                          ▼
                                   output (L × d_v)
""")


# =============================================================================
# Part 1. 单头 Attention 逐步拆解（教学重点：每一步都打印中间矩阵）
# =============================================================================
def demo_single_head_attention():
    section("Part 1. 单头 Attention 逐步拆解（句子：我 爱 机器 学习）")
    print(f"  超参数：序列长度 L = {SEQ_LEN}，模型维度 d_model = {D_MODEL}，"
          f"单头 d_k = {D_MODEL}")

    # ---------------- Step 1: 线性投影得到 Q / K / V ----------------
    step("Step 1. 线性投影：Q = X·W_Q，K = X·W_K，V = X·W_V")
    print("  三个投影矩阵是模型【可学习的参数】（训练时由梯度下降更新）。")
    print("  几何意义：把同一个词向量 X[i] 投影到三个不同的『角色空间』——")
    print("            它想找什么(Q)、它能被怎样找到(K)、它携带什么内容(V)。\n")

    print_matrix(X, "输入 X（每行一个 token 的词向量，这里用 one-hot 方便核对）",
                 TOKENS, [f"dim{c}" for c in range(D_MODEL)])
    print()
    print_matrix(W_Q, "W_Q（查询投影矩阵，行=token 的查询模板）",
                 TOKENS, [f"dim{c}" for c in range(D_MODEL)])

    Q = matmul(X, W_Q)
    K = matmul(X, W_K)
    V = matmul(X, W_V)

    print()
    print_matrix(Q, "Q = X·W_Q（因为 X 是 one-hot，Q 的第 i 行就是 W_Q 的第 i 行！）",
                 TOKENS, [f"dim{c}" for c in range(D_MODEL)])
    print("      ↑ 读法：『爱』的查询 = [2,0,0,0]，即它主要沿第 0 维找信息（找主语）")
    print()
    print_matrix(K, "K = X·W_K（每个 token 亮出自己的检索标签）",
                 TOKENS, [f"dim{c}" for c in range(D_MODEL)])
    print("      ↑ 读法：『我』的键 = [2,0,0,0]，标签在第 0 维 —— 正好能被『爱』的查询命中")
    print()
    print_matrix(V, "V = X·W_V（W_V=单位阵，所以 V=X：每个 token 的值就是它自己）",
                 TOKENS, [f"dim{c}" for c in range(D_MODEL)])

    # ---------------- Step 2: Q·Kᵀ 打分 ----------------
    step("Step 2. 打分：scores = Q·Kᵀ（谁和谁相关？）")
    print("  Q·Kᵀ 的第 (i,j) 元 = Q 的第 i 行 · K 的第 j 行 = 两个向量的点积。")
    print("  点积的几何意义：方向越一致值越大 → 『i 想找的』和『j 能提供的』越匹配。")
    print("  手工验证 (0,0)：Q[我]=[2,0,0,0] · K[我]=[2,0,0,0] = 2*2 = 4 ✓\n")

    raw_scores = matmul(Q, transpose(K))
    print_matrix(raw_scores, "原始得分矩阵 Q·Kᵀ（行=查询方，列=被查方）",
                 TOKENS, TOKENS)
    print("      ↑ 『爱』(行1) 对 『我』(列0) 得 4 分 —— 动词强烈关注主语")

    # ---------------- Step 3: /√d_k 缩放 ----------------
    step("Step 3. 缩放：scores / √d_k = scores / √4 = scores / 2")
    print("  【为什么要缩放？】假设 Q、K 各分量独立同分布、均值 0 方差 1，")
    print("  则点积 q·k 的方差 = d_k（维度越高，点积绝对值越大）。")
    print("  得分一大，softmax 就进入饱和区（最大值权重→1，其余→0，近似 one-hot），")
    print("  反向传播时梯度几乎为 0，训练停滞。除以 √d_k 恰好把方差拉回 1。")
    print(f"  本例 d_k = {D_MODEL}，√d_k = 2，所以所有得分减半：\n")

    d_k = D_MODEL
    scores = scale_matrix(raw_scores, 1.0 / math.sqrt(d_k))
    print_matrix(scores, f"缩放后得分 = Q·Kᵀ / √{d_k}",
                 TOKENS, TOKENS)

    # ---------------- Step 4: 无掩码 softmax（双向注意力） ----------------
    step("Step 4a. softmax 归一化（先看『不加因果掩码』的双向版本）")
    print("  对得分矩阵【每一行】做 softmax → 每行变成和为 1 的权重分布。")
    print("  行 i 的含义：第 i 个 token 把 100% 的注意力分配给句中所有 token。\n")

    weights_bi = [softmax(row) for row in scores]
    print_matrix(weights_bi, "注意力权重（双向，每行和=1）", TOKENS, TOKENS)
    print("      ↑ 『机器』(行2) 把 71.1% 注意力给了『爱』(列1) —— 宾语关注动词")
    print("        『学习』(行3) 给『我』『爱』各 36.6% —— 兼顾主语和动词")

    # ---------------- Step 5: causal mask ----------------
    step("Step 4b. 加因果掩码 causal mask（GPT 类 Decoder 的做法）")
    print("  自回归生成时，预测第 i 个词【只允许看前 i 个词】，禁止偷看未来。")
    print("  实现：把得分矩阵上三角（列 > 行 的位置）加 -inf，softmax 后权重=0。\n")

    mask = causal_mask(SEQ_LEN, SEQ_LEN)
    print_matrix(mask, "掩码矩阵（0=可见，-inf=禁止）", TOKENS, TOKENS)
    print("      ↑ 对角线及以下可见 —— 每个 token 能看自己和所有『左边』的 token\n")

    masked = add(scores, mask)
    print_matrix(masked, "加掩码后的得分（-inf 位置 softmax 后权重必为 0）",
                 TOKENS, TOKENS)

    weights = [softmax(row) for row in masked]
    print()
    print_matrix(weights, "最终注意力权重（因果版，每行和=1）", TOKENS, TOKENS)
    print("      ↑ 对比 4a：『爱』原本还能看后面的词，现在 88.1% 集中给『我』")
    print("        『机器』79% 给『爱』；『学习』是最后一个词，谁都能看，权重不变")

    # ---------------- Step 6: 加权求和 V ----------------
    step("Step 5. 加权求和：output = weights · V")
    print("  第 i 行输出 = Σ_j weights[i][j] × V[j]")
    print("  即：按注意力权重把所有 token 的值向量『抄写/混合』成新表示。\n")

    output = matmul(weights, V)
    print_matrix(output, "Attention 输出（L × d_v）", TOKENS,
                 [f"dim{c}" for c in range(D_MODEL)])
    print("      ↑ 因为 W_V=单位阵，输出第 i 行在数值上【正好等于】权重第 i 行！")
    print("        例如『爱』的输出 = 0.881×V[我] + 0.119×V[爱] + 0×… ")
    print("        = 0.881×[1,0,0,0] + 0.119×[0,1,0,0] = [0.881, 0.119, 0, 0] ✓")

    # ---------------- Step 7: attention 在 Transformer block 中的位置 ----------------
    step("Step 6. 放回全景：Attention 只是 Transformer Block 的一个部件")
    print("""
  一个完整的 Transformer 解码层（Decoder Layer）长这样：

      x ──► Attention ──► (+) ──► LayerNorm ──► FFN ──► (+) ──► LayerNorm ──► 出
      │        ▲          ▲                      ▲       ▲
      └────────┼──────────┘   残差连接           └───────┘   残差连接
               │            （保底通道，防止梯度消失/信息丢失）
      （输入 Q/K/V 都来自 x）

    · 残差连接 x + Attention(x)：让注意力输出是『增量修正』而非完全替换
    · LayerNorm：把每个 token 的向量拉回稳定分布，训练更稳
    · FFN（前馈网络，两层 MLP）：逐 token 独立地做非线性变换，
      负责存储/加工知识；Attention 负责『搬运』信息，FFN 负责『消化』信息
    · 真实模型堆叠几十层（如 GPT-3 有 96 层），每层都重复上面的结构
""")


# =============================================================================
# Part 2. 多头注意力 Multi-Head Attention
# =============================================================================
def demo_multi_head_attention():
    section("Part 2. 多头注意力 Multi-Head Attention（2 个头，各 2 维）")

    N_HEADS = 2                     # 头数 h
    D_HEAD = D_MODEL // N_HEADS     # 每头维度 d_head = d_model / h = 2
    print(f"  超参数：d_model = {D_MODEL}，头数 h = {N_HEADS}，"
          f"每头维度 d_head = {D_HEAD}")
    print("""
  【为什么要多头？】一个头只有一种"视角"，看不全：
    · 有的头想捕捉语法关系（动词→主语）
    · 有的头想捕捉位置规律（相邻词、同奇偶位置）
    · 有的头只想盯着句首（真实大模型中确实存在大量"BOS/句首注意力头"）
  多头 = 把 d_model 维大空间切成 h 个小空间，每个头在自己的小空间里
  独立做一遍完整的 attention，最后把各头结果拼接、再投影融合。
  代价几乎为零：h 个 d_head 维的头，总计算量 ≈ 1 个 d_model 维的大头。

  本例两个头被设计成两种截然不同的模式（权重是手工设计的，便于观察）：
    · Head 0 = 『同奇偶位置头』：只关注和自己位置奇偶相同的 token
    · Head 1 = 『句首头』：      所有人都关注句首的『我』
""")

    # ---- 多头版的投影矩阵：列 0~1 归 Head 0，列 2~3 归 Head 1 ----
    # W_Q 的第 i 行前 2 列 = Head0 中 token i 的查询；后 2 列 = Head1 的查询
    W_Q_MHA = [[1, 0,  1, 0],    # "我"  : h0 查 e0(偶数位) | h1 查"句首标签"
               [0, 1,  1, 0],    # "爱"  : h0 查 e1(奇数位) | h1 查"句首标签"
               [1, 0,  1, 0],    # "机器": h0 查 e0        | h1 查"句首标签"
               [0, 1,  1, 0]]    # "学习": h0 查 e1        | h1 查"句首标签"
    # W_K：h0 中 token j 的键 = e_{j mod 2}（亮出奇偶标签）
    #      h1 中只有句首"我"亮 [1,0] 标签，其余亮 [0,1]
    W_K_MHA = [[1, 0,  1, 0],
               [0, 1,  0, 1],
               [1, 0,  0, 1],
               [0, 1,  0, 1]]
    # W_V：h0 的值 = 自己的奇偶 one-hot；h1 只有句首"我"携带非零值 [1,0]
    W_V_MHA = [[1, 0,  1, 0],
               [0, 1,  0, 0],
               [1, 0,  0, 0],
               [0, 1,  0, 0]]
    # 输出投影：单位阵（真实模型中 W_O 会把各头信息混合/变换）
    W_O = [[1, 0, 0, 0],
           [0, 1, 0, 0],
           [0, 0, 1, 0],
           [0, 0, 0, 1]]

    # ---- Step 1: 整体投影（和单头完全一样，只是矩阵语义变了） ----
    step("Step 1. 整体投影 Q/K/V = X·W（一次算完，再切给各头）")
    Q = matmul(X, W_Q_MHA)
    K = matmul(X, W_K_MHA)
    V = matmul(X, W_V_MHA)
    print_matrix(Q, "Q (L×d_model)，前 2 列将归 Head0，后 2 列归 Head1",
                 TOKENS, ["h0-d0", "h0-d1", "h1-d0", "h1-d1"])

    # ---- Step 2: 拆头（纯切片，无计算） ----
    step("Step 2. 拆头：沿特征维均切成 2 份（只是切片，没有任何计算）")
    Q_heads = split_heads(Q, N_HEADS)
    K_heads = split_heads(K, N_HEADS)
    V_heads = split_heads(V, N_HEADS)
    print_matrix(Q_heads[0], "Head 0 的 Q (L×d_head=2)", TOKENS, ["d0", "d1"])
    print()
    print_matrix(Q_heads[1], "Head 1 的 Q (L×d_head=2)", TOKENS, ["d0", "d1"])
    print("      ↑ Head1 所有 token 的查询都是 [1,0]：大家都在找同一个标签（句首）")

    # ---- Step 3: 每个头独立做完整的 attention ----
    step("Step 3. 每个头独立做一遍完整 Attention（并行、互不干扰）")
    mask = causal_mask(SEQ_LEN, SEQ_LEN)
    head_outputs = []
    for h in range(N_HEADS):
        w_h, out_h = attention(Q_heads[h], K_heads[h], V_heads[h], mask=mask)
        print_matrix(w_h, f"Head {h} 的注意力权重（因果掩码后）", TOKENS, TOKENS)
        print()
        head_outputs.append(out_h)

    print("      ↑ Head0：『机器』(行2) 只看偶数位的『我』和『机器』(各 40%)")
    print("        Head1：所有行第 0 列都最大 —— 人人关注句首『我』，且随距离衰减")

    # ---- Step 4: 拼接 ----
    step("Step 4. 拼接：concat(Head0 输出, Head1 输出) → (L × d_model)")
    concat = concat_heads(head_outputs)
    print_matrix(concat, "拼接结果（前 2 维来自 Head0，后 2 维来自 Head1）",
                 TOKENS, ["h0-d0", "h0-d1", "h1-d0", "h1-d1"])

    # ---- Step 5: 输出投影 ----
    step("Step 5. 输出投影：output = concat · W_O")
    output = matmul(concat, W_O)
    print_matrix(output, "Multi-Head Attention 最终输出（L × d_model）",
                 TOKENS, ["h0-d0", "h0-d1", "h1-d0", "h1-d1"])
    print("""      解读（W_O=单位阵，所以输出=拼接结果，方便阅读）：
        · 前 2 维（Head0 贡献）：编码了"同奇偶位置"的聚合信息
          如『机器』= [0.802, 0.198]：80% 信息来自偶数位（自己+我）
        · 后 2 维（Head1 贡献）：编码了"句首"信息
          如『学习』= [0.403, 0]：抄写了 40% 的句首『我』
        一个 token 的最终表示 = 多种关注视角的信息拼盘 → 这就是多头的价值！""")


# =============================================================================
# Part 3. 掩码大全：padding / causal / 叠加
# =============================================================================
def demo_masks():
    section("Part 3. 掩码大全：padding mask 与 causal mask 的叠加")

    print("""  batch 训练时，一个 batch 里的句子长短不一，必须用 <pad> 填充到统一长度。
  <pad> 是无意义的填充符，若不遮挡会发生两件坏事：
    ① 真实 token 的注意力会"漏"到 <pad> 上 → 表示被污染
    ② 模型可能学会"关注 pad"这种作弊模式
  本节用 batch 里的短句『你好 世界 <pad> <pad>』演示遮挡前后的差别。
""")
    # 短句：前 2 个 token 有效，后 2 个是 <pad>（词向量用全零表示，反正会被遮住）
    TOKENS_B = ["你好", "世界", "<pad>", "<pad>"]
    X_B = [[1, 0, 0, 0],
           [0, 1, 0, 0],
           [0, 0, 0, 0],      # <pad>：全零向量（内容无所谓，反正要被 mask）
           [0, 0, 0, 0]]
    VALID_LEN = 2              # 有效长度

    Q_B = matmul(X_B, W_Q)
    K_B = matmul(X_B, W_K)
    V_B = matmul(X_B, W_V)

    # ---- 不加 padding mask：注意力泄漏 ----
    step("情形 A. 不加 padding mask —— <pad> 偷走了注意力！")
    scores_B = scale_matrix(matmul(Q_B, transpose(K_B)), 1.0 / math.sqrt(D_MODEL))
    w_leak = [softmax(row) for row in scores_B]
    print_matrix(w_leak, "注意力权重（未遮挡）", TOKENS_B, TOKENS_B)
    print(f"""      ↑ 『你好』(行0) 本应只关注句内，结果 {(1 - w_leak[0][0] - w_leak[0][1]) * 100:.1f}% 的注意力
        被两个 <pad>（列2、列3）偷走了！输出表示因此被污染。""")

    # ---- 加 padding mask ----
    step("情形 B. 加 padding mask —— <pad> 权重精确归零")
    pmask = padding_mask(VALID_LEN, SEQ_LEN, SEQ_LEN)  # 本句的 padding 掩码 (L×S)
    print_matrix(pmask, "padding 掩码（有效长度=2，之后全 -inf）",
                 TOKENS_B, TOKENS_B)
    w_pad = [softmax(row) for row in add(scores_B, pmask)]
    print()
    print_matrix(w_pad, "注意力权重（padding 遮挡后）", TOKENS_B, TOKENS_B)
    print("""      ↑ 『你好』现在把 88.1% 给自己、11.9% 给『世界』，<pad> 列精确为 0。
        （行2、行3 是 <pad> 自己的输出，训练时会被丢弃，不用在意）""")

    # ---- causal + padding 叠加 ----
    step("情形 C. causal mask + padding mask 叠加（Decoder 训练的标准配置）")
    cmask = causal_mask(SEQ_LEN, SEQ_LEN)
    both = combine_masks(cmask, pmask)
    print_matrix(both, "叠加掩码 = min(causal, padding)：任一禁止即禁止",
                 TOKENS_B, TOKENS_B)
    w_both = [softmax(row) for row in add(scores_B, both)]
    print()
    print_matrix(w_both, "最终权重（既不看未来，也不看 <pad>）", TOKENS_B, TOKENS_B)
    print("""      ↑ 『你好』(行0)：causal 只许看列0，padding 许看列0~1 → 交集只剩列0
        『世界』(行1)：两个约束都许看列0~1 → 权重 [0.881, 0.119, 0, 0]
        记忆口诀：多个 mask 叠加 = 逐位置取"更严"的那个（0 与 -inf 取 min）""")


# =============================================================================
# Part 4. KV Cache：推理加速的核心
# =============================================================================
def demo_kv_cache():
    section("Part 4. KV Cache：大模型逐词生成为什么快？")

    print("""  自回归生成（GPT 式）分两个阶段：
    · prefill（预填充）：prompt 的 L 个 token 【一次性】送入，
      计算所有位置的 K/V 并存入缓存，产出第一个新词
    · decode（逐词生成）：每步只来【1 个】新 token：
        ① 只算这个 token 自己的 q / k / v（1×d，而不是 L×d）
        ② 把新的 k / v 追加进缓存
        ③ 用新的 q 与【整个缓存】的 K/V 做 attention → 输出 → 下一个词

  【为什么可以缓存？】历史 token 的 K/V 只由它们自己的向量经 W_K/W_V 投影得到，
  与后面来了什么新 token 毫无关系 —— 算一次就永远有效，何必每步重算？
  （Q 不能缓存：每步只有新 token 需要查询，历史 token 的 Q 用过即弃）
""")

    # ---- 阶段 1: prefill ----
    step("阶段 1. prefill：把『我 爱 机器 学习』一次算完，缓存 K/V")
    K_cache = matmul(X, W_K)          # (4×4) 缓存起来
    V_cache = matmul(X, W_V)          # (4×4) 缓存起来
    Q_all = matmul(X, W_Q)
    _, outputs = attention(Q_all, K_cache, V_cache, mask=causal_mask(SEQ_LEN, SEQ_LEN))
    print_matrix(K_cache, "K_cache（4 个 token 的键，之后不再重算）",
                 TOKENS, [f"dim{c}" for c in range(D_MODEL)])
    print(f"""
      prefill 产出 4 个位置的输出，其中【最后一行】（对应『学习』）
      用来预测第 5 个 token。假设模型预测出『！』，进入 decode 阶段。""")

    # ---- 阶段 2: decode ----
    step("阶段 2. decode：新 token『！』到来，只算它自己的 q/k/v")
    x_new = [[1, 0, 0, 1]]                       # 『！』的词向量（示意）
    q_new = matmul(x_new, W_Q)                   # 只算 1 个 token 的 Q (1×4)
    k_new = matmul(x_new, W_K)                   # 只算 1 个 token 的 K
    v_new = matmul(x_new, W_V)                   # 只算 1 个 token 的 V
    print(f"  q_new = x_new·W_Q = {q_new[0]}   ← 只有 1 行！历史 4 个 token 的 Q/K/V 全部复用缓存")

    # 新 k/v 追加进缓存（供下一个 token 使用）
    K_cache = K_cache + k_new                    # (5×4)
    V_cache = V_cache + v_new                    # (5×4)
    print(f"  k_new = {k_new[0]}  追加进 K_cache → 形状 {len(K_cache)}×{len(K_cache[0])}")
    print(f"  v_new = {v_new[0]}  追加进 V_cache → 形状 {len(V_cache)}×{len(V_cache[0])}")

    # 新 q 与整个缓存做 attention。
    # 注意：这里【不需要 causal mask】—— 新 token 就是序列最后一个，
    # 它天然只被允许看到"全部历史 + 自己"，因果性自动满足！
    w_new, out_new = attention(q_new, K_cache, V_cache)
    print()
    print_matrix(w_new, "新 token 的注意力权重（1×5，对全部缓存位置）",
                 ["！"], TOKENS + ["！"])
    print_matrix(out_new, "新 token 的输出（1×4）", ["！"],
                 [f"dim{c}" for c in range(D_MODEL)])
    print("      ↑ 『！』把 44.7% 注意力给了『我』（整句主语）、44.7% 给了自己")

    # ---- 计算量对比 ----
    step("计算量对比：以『生成 1000 个 token、d_model=4096』为例")
    T, d = 1000, 4096
    # 无 cache：第 t 步要对全部 t 个 token 重算 K/V 投影 → 总量 Σt·d²
    no_cache = sum(range(1, T + 1)) * d * d
    # 有 cache：每步只算 1 个 token 的 k/v → 总量 T·d²
    has_cache = T * d * d
    print(f"""    仅 K/V 投影的乘加次数：
      无 cache : Σ(t=1..{T}) t·d² ≈ {no_cache:.2e} 次
      有 cache : {T}·d²          ≈ {has_cache:.2e} 次
      → 投影部分省约 {no_cache / has_cache:.0f} 倍

    attention 打分部分（Q·Kᵀ）更夸张：
      无 cache : 每步重算整个 t×t 矩阵 → 总量 ~ O(T³·d)
      有 cache : 每步只算 1×t 一行     → 总量 ~ O(T²·d)
      → 从立方复杂度降为平方复杂度

    这就是为什么 ChatGPT 回答你的问题（prefill）很快，
    而逐字往外蹦（decode）时显存里一直躺着一大块 KV Cache。""")


# =============================================================================
# Part 5. （可选）与 PyTorch 官方实现数值对齐验证
# =============================================================================
def demo_torch_validation():
    section("Part 5. 与 PyTorch 官方实现数值对齐验证（可选）")
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("""  当前环境未安装 PyTorch，跳过本节。
  （前四节的手写实现已完整展示计算过程；安装 torch 后重跑本脚本，
   会自动用 F.scaled_dot_product_attention 验证手写结果是否一致）""")
        return

    print("  用 Part 1 的 X / W_Q / W_K / W_V，对比手写实现与官方 SDPA：\n")
    # torch 张量（float64 保证对比精度）
    X_t = torch.tensor(X, dtype=torch.float64)
    Q_t = X_t @ torch.tensor(W_Q, dtype=torch.float64)
    K_t = X_t @ torch.tensor(W_K, dtype=torch.float64)
    V_t = X_t @ torch.tensor(W_V, dtype=torch.float64)

    # 官方融合算子 scaled_dot_product_attention：
    #   期望形状 (B, H, L, E)，内部自动完成 打分/√E + 因果掩码 + softmax + 加权
    out_official = F.scaled_dot_product_attention(
        Q_t.unsqueeze(0).unsqueeze(0),      # (1, 1, 4, 4)
        K_t.unsqueeze(0).unsqueeze(0),
        V_t.unsqueeze(0).unsqueeze(0),
        is_causal=True,                     # 上三角 -inf，与手写 causal_mask 一致
    ).squeeze(0).squeeze(0)                 # (4, 4)

    # 手写实现（本脚本 Part 1 的同款计算）
    _, out_manual = attention(Q_t.tolist(), K_t.tolist(), V_t.tolist(),
                              mask=causal_mask(SEQ_LEN, SEQ_LEN))
    out_manual_t = torch.tensor(out_manual, dtype=torch.float64)

    ok = torch.allclose(out_official, out_manual_t, atol=1e-9)
    print(f"  官方 SDPA 输出与手写实现 allclose(atol=1e-9): {ok}")
    print("  ✅ 数值完全一致 —— 手写的每一步都和 PyTorch 官方算子等价！"
          if ok else
          "  ❌ 数值不一致，请检查实现！")


# =============================================================================
# Part 6. 位置编码：为什么 Attention 需要"顺序感知"
# =============================================================================
def demo_positional_encoding():
    section("Part 6. 位置编码：Attention 天生无序，必须补上位置信息")

    print("""  【为什么需要位置编码？】
    Attention 的打分公式 scores = Q·Kᵀ/√d_k 只比较两个向量的【内容方向】，
    完全不看它们在句中的【位置】。把输入序列打乱顺序，只要每个 token 的
    向量不变，两两之间的得分就完全一样 —— Attention 本质是"集合运算"
    而非"序列运算"，它自己分不清『我爱机器学习』和『学习机器爱我』。
    RNN 按顺序逐词处理、位置内生；Transformer 抛弃了循环结构，
    就必须【额外】把位置信息补进词向量：

        最终输入 = 词向量 X[i] + 位置向量 P[i]

    下面用三个例子讲清三种主流方案。
""")

    # ---- 例子 1: 可学习绝对位置编码 APE ----
    step("例子 1. 可学习绝对位置编码（Learned APE）—— BERT / GPT-2")
    print("""  机制：建一个可训练矩阵 P ∈ (max_len × d)，第 i 行就是位置 i 的编码，
        训练时和普通参数一样被梯度更新。

  【例：BERT 的 512 上限】
    BERT-base 的 max_len = 512，P 是 512×768 的可训练矩阵：
        输入:  [CLS] 我 爱 机器 学习 [SEP] <pad>...
        位置:    0    1   2    3    4    5   ...
        加位置:  x0+P[0], x1+P[1], ..., x5+P[5]
    推理时若来了一句 600 token 的句子 —— P 矩阵只有 512 行，
    第 513~600 行【根本不存在】，直接报错。这就是"无法外推"的硬伤：
    不是效果变差，是【没有定义】。

  【例：GPT-2 的"位置 0 偏好"】
    GPT-2 训练后 P[0]（句首位置）学到的向量与很多词向量点积很大，
    模型对句首 token 特别敏感 —— 这正是本脚本 Head 1（句首头）模拟的
    现象。APE 学到的是【绝对位置】的函数：P[3] 只知道"我是第 3 个"，
    不知道"我离句首 3 步、离句尾还有多远"。

  直觉：APE 像给每个座位发【固定编号的椅子】—— 椅子只有 512 把，
        第 513 个人没椅子坐；且椅子编号是训练时"坐惯了"的，换排法就乱。
""")

    # ---- 例子 2: 正弦位置编码 ----
    step("例子 2. 正弦位置编码（Sinusoidal）—— 原版 Transformer")
    print("""  机制：
        P[i][2k]   = sin( i / 10000^(2k/d) )
        P[i][2k+1] = cos( i / 10000^(2k/d) )
        无参数、纯公式生成。

  【例：二进制计数器类比（d=4 手算）】
    取 4 维、波长递增，位置 0~5 的编码形似：
        位置0:  0 0 0 0
        位置1:  1 0 1 0     ← 低维(左)翻转快，高维(右)翻转慢
        位置2:  0 1 0 1
        位置3:  1 1 1 1
        位置4:  0 0 0 0     ← 最低维完成一个周期，回到 0
        位置5:  1 0 1 0
    每个位置得到独一无二的"波纹指纹"；相邻位置在低维上差异大
    （区分近邻），远处位置靠高维差异（编码远近）。

  【例：相对位置的线性性】
    sin/cos 满足和角公式：sin(θ+Δ) = sinθ·cosΔ + cosθ·sinΔ，
    即 P[i+Δ] 是 P[i] 乘一个【只依赖 Δ、不依赖 i】的固定旋转矩阵。
    模型只需学一个"相对位移检测器"（线性层即可），就能回答
    "这两个词隔多远" —— 这是原论文选它的核心理由。

  【例：外推的尴尬】
    公式对任意 i 都有定义（位置 10000 也能算），但训练时模型只见过
    0~1024 的波纹组合。推理时位置 2000 的低维分量已转了很多圈、
    高维分量进入从未见过的相位，注意力得分分布漂移 ——
    【"有定义"不等于"外推好"】。这是它被 RoPE 取代的主因之一。

  直觉：Sinusoidal 像给每个座位发【按公式生成的声波信号】——
        理论上无限供应，但模型只听过前 1024 个音，后面的音它"听不懂"。
""")

    # ---- 例子 3: RoPE ----
    step("例子 3. RoPE 旋转位置编码 —— Llama / Qwen / Mistral（工业界默认首选）")
    print("""  机制：不加在输入上，而是把 Q、K 向量按位置【旋转】：
    把 d 维两两配对，第 k 对用频率 ω_k = 10000^(-2k/d) 旋转角度 i·ω_k。
    点积中两个旋转的夹角只依赖 i-j：
        (R_i·q) · (R_j·k) = q · R_{j-i}·k     ← 得分只看相对距离

  【例：二维手算（一对维度）】
    设 q = [1,0]，k = [1,0]，ω = 0.1 rad/位置：
        i=0, j=3:  q 转 0°,  k 转 30° → 点积 = cos(30°) = 0.866
        i=5, j=8:  q 转 50°, k 转 80° → 点积 = cos(30°) = 0.866  ← 相同!
        i=0, j=6:  夹角 60°            → 点积 = cos(60°) = 0.5
    无论这对词在句首还是句尾，【相对距离一样得分就一样】——
    绝对位置彻底消失，只剩相对位置。

  【例：与 KV Cache 的天作之合】（呼应 Part 4）
    decode 阶段新 token 到来时：
      · 缓存里存的历史 K —— 旋转按各自位置算好后再缓存，永远有效
      · 新 token 的 q 按自己的位置旋转一次，与缓存中所有 K 点积，
        夹角自动 = 各自位置差
    RoPE 的旋转【只作用于 Q/K，不碰 V】，且与 FlashAttention 的分块
    计算、vLLM 的 paged attention 完全正交，工程上"零摩擦"。

  【例：外推与缩放（NTK / YaRN）】
    RoPE 原生外推也不行（训练 4k、推理 32k 时高频分量转了 8 倍圈数，
    得分崩坏）。但它有个独特性质：【频率是连续可调的】：
      · 位置插值 PI  ：位置 i 除以 8，把所有波"拉长"8 倍 —— 4k 训练的
        波纹覆盖到 32k，代价是近邻分辨率下降
      · NTK-aware    ：不均匀缩放 —— 高频(管近邻)少缩、低频(管远距)多缩
      · YaRN         ：再叠加温度修正，稳住长文本注意力分布
    Llama-2→3、Qwen 长上下文版本基本都靠这类方案把 4k 扩到 32k/128k。

  【短板：对比 ALiBi】
    ALiBi 直接给得分减 slope×|i-j|（离得越远扣分越多），外推性极强
    （训练 1k 推理 16k 仍可用），但位置信号是"一刀切的距离惩罚"，
    表达力弱于 RoPE 的多频旋转。工业界默认 RoPE，超长外推才考虑 ALiBi。
""")

    # ---- 对比速查表 ----
    step("三者对比速查表")
    print("""                APE(BERT/GPT-2)  Sinusoidal(原版)  RoPE(Llama/Qwen)
    形式        可训练矩阵,加输入  固定公式,加输入    旋转Q/K,只含相对位置
    参数        有(max_len×d)     无                 无
    相对位置    无(绝对)          弱(可线性导出)     原生
    外推        硬上限,无法外推   有定义但效果差     原生一般,PI/NTK/YaRN可扩
    生态        —                 —                  KV Cache/FlashAttn/vLLM零摩擦
    现状        老模型            基本弃用           工业界默认首选

  【和本脚本的呼应】
    本脚本没有显式位置编码，但 Head 0（奇偶位置头）和 Head 1（句首头）
    通过手工设计的投影矩阵把位置信息【隐含在权重行号里】（X 是 one-hot，
    第 i 行权重天然对应第 i 个位置）。真实模型不能这么干（词表巨大、
    同一词可出现在任意位置），所以才需要位置编码这种通用机制。
    另外 causal_mask 提供"顺序约束"（不许看未来），位置编码提供
    "顺序感知"（知道彼此距离），两者互补、缺一不可。
""")


# =============================================================================
# Part 7. 交叉注意力 Cross-Attention：Q 与 K/V 不同源
# =============================================================================
def demo_cross_attention():
    section("Part 7. 交叉注意力：翻译场景 —— Decoder 查询 Encoder")

    print("""  【Self-Attention vs Cross-Attention】
    · Self  ：Q、K、V 全部来自【同一句话】（X·W_Q / X·W_K / X·W_V）
              句子内部 token 互相"对视" —— GPT/BERT 全是这种
    · Cross ：Q 来自【目标句】，K/V 来自【源句】
              Encoder-Decoder 架构（翻译、Whisper 语音识别）的核心部件

    这就是 attention() 函数签名里 L 和 S 可以不同的真正用武之地：
        Q : (L, d)  ← 目标句 L 个 token（"我想找源句的什么信息？"）
        K : (S, d)  ← 源句   S 个 token（"源句每个词的检索标签"）
        V : (S, d)  ← 源句   S 个 token（"被选中后交付的内容"）
    得分矩阵是 (L×S)：目标句的每个词对源句的每个词打分。

  【演示：中→英 翻译】
    源句（Encoder 输出，中文）  : 我 爱 机器 学习      (S=4)
    目标句（Decoder 已生成，英文): I love machine      (L=3)
    看 "machine" 如何通过 cross-attention 找到 "机器"
""")

    SRC = ["我", "爱", "机器", "学习"]
    TGT = ["I", "love", "machine"]
    L, S = len(TGT), len(SRC)

    # 源句 X（one-hot 4 维）与目标句 X（one-hot 3 维，各自独立编码）
    X_src = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    X_tgt = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    # 手工设计权重：让 "machine"(目标位置2) 的查询命中 "机器"(源位置2)
    # 目标句 W_Q (3×4)：I 查源句位置0，love 查位置1，machine 查位置2
    W_Q_cross = [[2, 0, 0, 0],
                 [0, 2, 0, 0],
                 [0, 0, 2, 0]]
    # 源句 W_K (4×4)：第 j 个源词亮出"我是第 j 个词"的标签
    W_K_cross = [[2, 0, 0, 0],
                 [0, 2, 0, 0],
                 [0, 0, 2, 0],
                 [0, 0, 0, 2]]
    # 源句 W_V：单位阵 —— 被选中后交付自己的 one-hot
    W_V_cross = [[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 1, 0],
                 [0, 0, 0, 1]]

    step("Step 1. Q 来自目标句，K/V 来自源句（两套独立的投影）")
    Q = matmul(X_tgt, W_Q_cross)      # (3×4) 目标句的查询
    K = matmul(X_src, W_K_cross)      # (4×4) 源句的键
    V = matmul(X_src, W_V_cross)      # (4×4) 源句的值
    print_matrix(Q, "Q = X_tgt·W_Q（3×4，行=目标词）", TGT,
                 [f"dim{c}" for c in range(4)])
    print()
    print_matrix(K, "K = X_src·W_K（4×4，行=源词）", SRC,
                 [f"dim{c}" for c in range(4)])
    print("      ↑ 注意：Q 有 3 行、K 有 4 行 —— L ≠ S，这正是 cross-attention 的标志")

    step("Step 2. 打分：Q·Kᵀ 得到 (3×4) 的 L×S 得分矩阵")
    scores = scale_matrix(matmul(Q, transpose(K)), 1.0 / math.sqrt(4))
    print_matrix(scores, "得分矩阵（行=目标词，列=源词）", TGT, SRC)
    print("      ↑ 对角线得分 2.0 最大：I↔我、love↔爱、machine↔机器 一一对应")

    step("Step 3. softmax + 加权求和（cross-attention 不用 causal mask！）")
    print("""  【关键区别：为什么 cross-attention 不需要 causal mask？】
    causal mask 的目的是"生成时不能偷看【自己】的未来词"。
    而 K/V 来自【源句】—— 源句是 Encoder 一次性完整编码好的，
    对 Decoder 来说全部是"过去"，没有未来可言，全部可见。
    （Decoder 内部的 self-attention 才需要 causal mask，
     两层 attention 各管各的掩码策略，互不干扰。）
""")
    weights = [softmax(row) for row in scores]
    print_matrix(weights, "cross-attention 权重（每行和=1，行=目标词）", TGT, SRC)
    output = matmul(weights, V)
    print()
    print_matrix(output, "cross-attention 输出 (3×4)", TGT,
                 [f"dim{c}" for c in range(4)])
    print("""      ↑ 读法：『machine』的输出 ≈ [0.096, 0.096, 0.711, 0.096]
        = 71.1% 抄写源句『机器』的信息 + 各 9.6% 的其他源词残余权重
        —— 目标词的表示被"对齐后的源词信息"替换/增强，
          这就是翻译时"看着原文写译文"的机制。
        （得分 0 的其他源词列仍分到 9.6% 权重 —— 软检索，同 Part 2 的 0.198）""")


# =============================================================================
# Part 8. 完整 Transformer Block：RMSNorm / SwiGLU / Pre-Norm 残差
# =============================================================================
def demo_transformer_block():
    section("Part 8. 完整 Transformer Block（现代 Llama 风格）")

    print("""  Part 1 的"全景图"画了 Attention/FFN/LayerNorm/残差，但没实现。
    本节补齐一个【现代风格】的完整 Block（Llama/Qwen 同款结构）：

      x ──► RMSNorm ──► Attention ──► (+) ──► RMSNorm ──► FFN(SwiGLU) ──► (+) ──► 出
      │                                  │    │                              │
      └────────── 残差 ① ───────────────┘    └────────── 残差 ② ───────────┘

    与 2017 原论文的三个关键差异：
      · LayerNorm → RMSNorm     （去掉均值中心化，少一次统计，快 ~10%）
      · ReLU/GELU → SwiGLU      （门控激活，现代模型标配）
      · Post-Norm → Pre-Norm    （残差主干上"无运算"，深层可训稳）
""")

    # ---- 组件 1: RMSNorm ----
    step("组件 1. RMSNorm（Root Mean Square LayerNorm）")
    print("""  LayerNorm：先减均值、除标准差，再仿射 —— 两个统计量
    RMSNorm  ：只除"均方根"，不减均值 —— 一个统计量，更简单更快：

        RMSNorm(x) = x / sqrt( mean(x²) + ε ) * g     （g 是可学习增益）

    为什么敢不减均值？实验发现"中心化"对效果贡献很小，
    而"缩放到单位尺度"才是稳定训练的关键。Llama/Qwen 全用 RMSNorm。
""")
    def rmsnorm(x, g=None, eps=1e-6):
        rms = math.sqrt(sum(v * v for v in x) / len(x) + eps)
        out = [v / rms for v in x]
        if g is not None:
            out = [o * gi for o, gi in zip(out, g)]
        return out

    x_demo = [1.0, 2.0, 3.0, 4.0]
    print(f"  输入 x = {x_demo}")
    print(f"  RMS    = sqrt((1+4+9+16)/4) = {math.sqrt(30/4):.4f}")
    print(f"  输出   = {[round(v, 4) for v in rmsnorm(x_demo)]}")
    print("  ↑ 每个分量被拉回 ~单位尺度，向量方向不变（只缩放不旋转）")

    # ---- 组件 2: SwiGLU FFN ----
    step("组件 2. SwiGLU 前馈网络（门控激活）")
    print("""  原论文 FFN：FFN(x) = ReLU(x·W1)·W2
    SwiGLU   ：FFN(x) = (Swish(x·W1) ⊙ x·W3)·W2
                                ↑门控值      ↑候选内容

    Swish(z) = z · sigmoid(z)   （平滑版 ReLU，负区不全灭）
    ⊙ 是逐元素相乘 —— W3 路径的输出当"门"：决定 W1 路径的哪些特征放行。
    两条独立投影 + 门控乘法 = 比单路 ReLU 表达力更强。
    代价：多一个矩阵 → 惯例把隐藏维从 4d 调成 8d/3 保持参数量持平。
    FFN 参数量约占整个模型的 2/3 —— 它才是"知识存储"的主要场所，
    Attention 负责『搬运』信息，FFN 负责『消化/存取』知识。
""")
    def swish(z):
        return z / (1.0 + math.exp(-z))          # z * sigmoid(z)

    def swiglu_ffn(x, W_gate, W_up, W_down):
        """x: (1×d) 行向量；三个矩阵 (d×h)(d×h)(h×d)"""
        g = matmul(x, W_gate)                     # 门控分支
        u = matmul(x, W_up)                       # 候选内容分支
        h = [[swish(gv) * uv for gv, uv in zip(gr, ur)]
             for gr, ur in zip(g, u)]             # SwiGLU 核心乘法
        return matmul(h, W_down)

    # 4 维输入、2 维隐藏层的小例子
    W_gate = [[1, 0], [0, 1], [1, 1], [0, 0]]
    W_up   = [[1, 0], [0, 1], [0, 0], [1, 1]]
    W_down = [[1, 0, 0, 0], [0, 1, 0, 0]]
    x_row = [1.0, 2.0, 3.0, 4.0]
    g = matmul([x_row], W_gate)[0]
    u = matmul([x_row], W_up)[0]
    print(f"  x        = {x_row}")
    print(f"  门 g     = x·W_gate = {g}")
    print(f"  候选 u   = x·W_up   = {u}")
    print(f"  Swish(g) = {[round(swish(v), 4) for v in g]}")
    print(f"  门控后 h = Swish(g)⊙u = "
          f"{[round(swish(gv) * uv, 4) for gv, uv in zip(g, u)]}")
    print(f"  输出     = h·W_down = {swiglu_ffn([x_row], W_gate, W_up, W_down)[0]}")
    print("  ↑ h[0]=0.73×1：门只放行了 73% 的候选特征 0；h[1]=0.95×2 同理")

    # ---- 组件 3: Pre-Norm 残差 ----
    step("组件 3. Pre-Norm vs Post-Norm（残差结构的关键选择）")
    print("""  Post-Norm（2017 原论文）：
        h = LayerNorm( x + Attention(x) )      ← Norm 在残差【之后】
    Pre-Norm（GPT-2 起，现代标配）：
        h = x + Attention( RMSNorm(x) )        ← Norm 在子层【之前】

    【为什么 Pre-Norm 更稳？】
    Post-Norm 的残差主干上每次都要过一次 Norm —— 深层堆叠后，
    梯度沿主干回传时被反复缩放，容易消失/爆炸，原论文训 12 层
    就要 warmup 小心伺候。
    Pre-Norm 的主干是【纯加法恒等通路】：
        x_out = x + f(x) + g(x + f(x)) + ...
    梯度可以沿 "+" 直通最底层，几十上百层也能稳定训练。
    代价：表示能力略弱于 Post-Norm（同等深度效果略降），
    深度换稳定性，现代大模型一致选 Pre-Norm。
""")

    # ---- 总装：跑一个完整 Block ----
    step("总装：对一个 token 跑完整 Block（数据流逐层打印）")
    print("""  用 Part 1 的句子『我 爱 机器 学习』，逐 token 过一遍：
    Block(x) = x + Attention(RMSNorm(x))          ← 残差①
             然后 + SwiGLU_FFN(RMSNorm(·))        ← 残差②
    （Attention 部分复用 Part 1 的 W_Q/W_K/W_V；为聚焦结构，
     RMSNorm 增益 g 取全 1，FFN 用上面的小矩阵按 4 维对齐）
""")
    # RMSNorm 整行矩阵
    def rmsnorm_rows(M):
        return [rmsnorm(row) for row in M]

    # 残差①：x + Attention(RMSNorm(x))
    x_norm = rmsnorm_rows(X)
    Q = matmul(x_norm, W_Q)
    K = matmul(x_norm, W_K)
    V = matmul(x_norm, W_V)
    _, attn_out = attention(Q, K, V, mask=causal_mask(SEQ_LEN, SEQ_LEN))
    h = add(X, attn_out)                          # 残差相加
    print_matrix(attn_out, "Attention(RMSNorm(x)) 输出", TOKENS,
                 [f"dim{c}" for c in range(D_MODEL)])
    print()
    print_matrix(h, "残差① 后：h = x + Attention(RMSNorm(x))", TOKENS,
                 [f"dim{c}" for c in range(D_MODEL)])
    print("      ↑ 对比 x（one-hot）：『爱』的行 = [1,1,0,0]+注意力增量 —— 原信息保留+新信息叠加")

    # 残差②：h + FFN(RMSNorm(h))
    h_norm = rmsnorm_rows(h)
    ffn_out = [swiglu_ffn([row], W_gate, W_up, W_down)[0] for row in h_norm]
    block_out = add(h, ffn_out)
    print()
    print_matrix(block_out, "Block 最终输出：h + SwiGLU_FFN(RMSNorm(h))",
                 TOKENS, [f"dim{c}" for c in range(D_MODEL)])
    print("""      ↑ 一个 Block 完成。真实模型把这一结构堆叠几十层
        （GPT-3 96 层、Llama-3-70B 80 层），每层重复：
        搬运(Attention) → 消化(FFN) → 残差保底 → 尺度归一。""")


# =============================================================================
# Part 9. 训练与推理：交叉熵 loss / teacher forcing / 采样策略
# =============================================================================
def demo_training_and_sampling():
    section("Part 9. 训练与推理：loss 怎么算、词怎么选")

    # ---- 9.1 训练目标：next-token 交叉熵 ----
    step("9.1 训练目标：next-token prediction 的交叉熵 loss")
    print("""  【训练任务】给前 i 个词，预测第 i+1 个词（causal mask 保证不泄漏）。
    【teacher forcing】训练时整句一次性输入，"标准答案"就是输入右移一位：

        输入  : 我   爱   机器  学习
        目标  : 爱   机器 学习  <eos>
                  ↑     ↑    ↑    ↑
              用位置0预测 位置1预测 …（并行算完所有位置的 loss）

    每个位置的 loss = 交叉熵 = -log( p(正确词) )
    总 loss = 所有位置取平均。梯度下降只更新 W_Q/W_K/W_V/W_O/FFN 等参数。
""")
    # 模拟位置 1（看到"我"，预测"爱"）的 logits：词表 [我,爱,机器,学习,!]
    vocab = ["我", "爱", "机器", "学习", "!"]
    logits = [1.0, 3.0, 0.5, 0.2, 1.5]           # 模型输出的原始分数
    probs = softmax(logits)                        # 复用本脚本的 softmax！
    print(f"  位置1（看到『我』）的 logits = {logits}")
    print(f"  softmax → 概率分布           = {[round(p, 4) for p in probs]}")
    target_idx = vocab.index("爱")
    loss = -math.log(probs[target_idx])
    print(f"  正确答案『爱』的概率 = {probs[target_idx]:.4f}")
    print(f"  loss = -log(0.5252) = {loss:.4f}")
    print("""  ↑ 模型越"自信且正确"，p→1，loss→0；预测错则 loss 巨大。
    训练 = 在海量文本上把所有位置的交叉熵总和压到最小。""")

    # ---- 9.2 采样策略 ----
    step("9.2 推理采样：从 logits 到蹦出字")
    print("""  推理时每步拿到下一个词的概率分布，怎么选？常见策略：

    · greedy   ：永远选概率最大的 —— 确定但呆板，容易复读机
    · temperature：logits 除以 T 再 softmax
        T<1 → 分布更尖（保守）；T>1 → 分布更平（放飞）；T=1 原始
    · top-k    ：只在概率前 k 名里采样，其余清零
    · top-p    ：只保留累计概率达 p 的最小集合（动态宽度），再采样
""")
    def sample_stats(logits, T=1.0, top_k=None, top_p=None):
        scaled = [l / T for l in logits]
        probs = softmax(scaled)
        if top_k is not None:
            order = sorted(range(len(probs)), key=lambda i: -probs[i])
            keep = set(order[:top_k])
            probs = [p if i in keep else 0.0 for i, p in enumerate(probs)]
        if top_p is not None:
            order = sorted(range(len(probs)), key=lambda i: -probs[i])
            cum, keep = 0.0, set()
            for i in order:
                cum += probs[i]; keep.add(i)
                if cum >= top_p:
                    break
            probs = [p if i in keep else 0.0 for i, p in enumerate(probs)]
        total = sum(probs)
        return [p / total for p in probs]          # 重归一化

    print(f"  原始 logits = {logits}（词表 {vocab}）\n")
    for label, kw in [
        ("greedy（T=1）", {}),
        ("T=0.5（更尖）", {"T": 0.5}),
        ("T=2.0（更平）", {"T": 2.0}),
        ("top-k=2", {"top_k": 2}),
        ("top-p=0.8", {"top_p": 0.8}),
    ]:
        p = sample_stats(logits, **kw)
        bar = " ".join(f"{v}:{round(q, 3)}" for v, q in zip(vocab, p))
        print(f"    {label:<14} → {bar}")
    print("""      ↑ T=0.5：『爱』概率升到 0.70（保守，几乎必选它）
        T=2.0：『爱』降到 0.35，其他词机会变大（多样但易胡说）
        top-k=2：只剩『爱』『!』两个候选，长尾词（0.02 的『学习』）出局
        top-p=0.8：动态保留累计 80% 的最小集合 —— 分布尖时少留、平时多留
      实践常用组合：T≈0.7 + top-p=0.9（兼顾质量与多样性）""")

    # ---- 9.3 训练/推理全景 ----
    step("9.3 全景：训练 vs 推理的数据流对比")
    print("""  【训练（一次前向并行算所有位置）】
    "我爱机器学习" → +位置编码 → N×Block → 每位置 logits
    → 与右移一位的目标算交叉熵 → 反向传播更新参数
    （causal mask 是并行训练的功臣：没有它，位置 i 会"抄"到答案）

  【推理（自回归逐词）】
    prefill：prompt 一次算完，缓存 K/V（Part 4）
    decode ：每步 1 个 token → logits → 采样策略选词 → 拼回输入 → 循环
    直到选出 <eos> 或达到长度上限

  【一句话总结本脚本全部内容】
    结构：位置编码 + N×(RMSNorm→Attention→残差→RMSNorm→SwiGLU→残差)
    训练：teacher forcing + 交叉熵 + causal mask 防泄漏
    推理：prefill 缓存 KV + decode 逐词 + temperature/top-k/top-p 采样
""")


def main():
    print("\n" + "╔" + "═" * 72 + "╗")
    print("║" + "  Transformers Attention 计算方式完全图解（纯 Python 实现）".center(56) + "║")
    print("╚" + "═" * 72 + "╝")

    demos = [
        ("直觉：软检索", demo_intuition),
        ("单头 Attention 逐步拆解", demo_single_head_attention),
        ("多头 Attention", demo_multi_head_attention),
        ("掩码大全", demo_masks),
        ("KV Cache 推理加速", demo_kv_cache),
        ("PyTorch 对齐验证", demo_torch_validation),
        ("位置编码", demo_positional_encoding),
        ("交叉注意力", demo_cross_attention),
        ("完整 Transformer Block", demo_transformer_block),
        ("训练与采样", demo_training_and_sampling),
    ]
    for name, fn in demos:
        try:
            fn()
        except Exception as e:  # 单节出错不影响其他节
            print(f"\n  ⚠️ 演示『{name}』出错: {e!r}")

    print("\n" + "=" * 74)
    print("  🎉 演示结束！核心公式回顾：")
    print("     Attention(Q,K,V) = softmax( Q·Kᵀ/√d_k + mask ) · V")
    print("     多头 = 拆头 → 各自 attention → 拼接 → ×W_O")
    print("     推理 = prefill 缓存 K/V + decode 每步只算增量")
    print("=" * 74)


if __name__ == "__main__":
    main()
