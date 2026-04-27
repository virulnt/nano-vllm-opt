# W8A8 权重/激活误差归因（决策门：SmoothQuant 是否解锁）

- git revision: `93d5ff7`；GPU: NVIDIA GeForce RTX 4070 SUPER；driver 610.43.02；torch 2.8.0+cu128；triton 3.4.0
- 模型：`/home/wangjinxi/huggingface/Qwen3-4B`（源 dtype BF16；case 名 `fp16` 沿用手册口径，实测是 BF16 oracle）
- 语料：wikitext-2 **test**，32×512 token；数据指纹 `327c3cb40a65af38…`
- 正式结果: 是
- 原始数据：`data/activation-attribution-cases.jsonl`、
  `data/activation-attribution-layers.jsonl`
- 四路全部使用 FP GEMM 的 fake-quant，排除真实 INT8 kernel 的数值差异。

## 1. 四配置 PPL

`corpus_ppl` 是 wikitext-2 test 全量口径，作为决策依据；`sample_ppl` 是早期用过的
短样本口径（`benchmarks/wikitext_sample.txt`，约 250 token），样本量不足以支撑结论，
只留作历史数字对位。

| case | corpus PPL | Δcorpus | sample PPL | Δsample |
|---|---:|---:|---:|---:|
| fp16 | 16.1484 | +0.0000 | 11.6768 | +0.0000 |
| w8a16_fake | 16.2389 | +0.0905 | 11.3986 | -0.2782 |
| w16a8_fake | 16.4168 | +0.2684 | 11.2860 | -0.3908 |
| w8a8_fake | 16.5779 | +0.4295 | 12.2017 | +0.5249 |

> **短样本口径不可用于结论**：w8a16_fake、w16a8_fake 的 sample PPL 反而**低于** FP 基准。
> 量化不会让模型变好，这说明 `wikitext_sample.txt`（约 250 token）的噪声已经大于
> 被测效应。本报告的一切结论只依据 corpus 口径；sample 列仅用于与历史数字对位，
> 不参与任何判定——精度门判定一律改用 corpus 口径重新标定。

## 2. 决策门

判定只用 corpus 口径（16352 token），不用短样本。

- W 单独掉点 ΔPPL(w8a16) = **+0.0905**
- A 单独掉点 ΔPPL(w16a8) = **+0.2684**
- A 占两者之和的比例 = **74.8%**

**结论：A 误差主导，值得走 SmoothQuant 类方案**（现行 `scripts/quantize_w8a8.py`
采用的 llm-compressor 社区配方 SmoothQuant α=0.8 + GPTQ 正是这个方向）

## 3. 逐 projection 聚合

误差列取该 projection 全部层的中位数；画像列同理。`relative_l2` 是**逐层局部**误差
（同一份真实输入下，只把该层换成 fake 量化后的输出偏差），不是误差累积，因此可跨层比较。

| projection | case | relative_l2 中位 | cosine 中位 | max_abs 中位 | 通道集中度 | token 集中度 | 重尾通道占比 | 偏斜度 | 主 pattern |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| qkv | w8a16_fake | 0.00705 | 0.999975 | 0.1250 | 17.03 | 2.54 | 0.0055 | +0.000 | fixed_channel |
| qkv | w16a8_fake | 0.02954 | 0.999564 | 0.5645 | 17.03 | 2.54 | 0.0055 | +0.000 | fixed_channel |
| qkv | w8a8_fake | 0.03021 | 0.999544 | 0.5625 | 17.03 | 2.54 | 0.0055 | +0.000 | fixed_channel |
| o | w8a16_fake | 0.01155 | 0.999933 | 0.0674 | 3.93 | 2.96 | 0.0000 | -0.002 | mild |
| o | w16a8_fake | 0.02532 | 0.999680 | 0.1094 | 3.93 | 2.96 | 0.0000 | -0.002 | mild |
| o | w8a8_fake | 0.02806 | 0.999607 | 0.1250 | 3.93 | 2.96 | 0.0000 | -0.002 | mild |
| gate_up | w8a16_fake | 0.00781 | 0.999969 | 0.1836 | 10.69 | 2.04 | 0.0016 | +0.000 | fixed_channel |
| gate_up | w16a8_fake | 0.02704 | 0.999635 | 0.3984 | 10.69 | 2.04 | 0.0016 | +0.000 | fixed_channel |
| gate_up | w8a8_fake | 0.02805 | 0.999607 | 0.4062 | 10.69 | 2.04 | 0.0016 | +0.000 | fixed_channel |
| down | w8a16_fake | 0.01204 | 0.999928 | 0.1816 | 15.04 | 7.50 | 0.0077 | +0.000 | fixed_channel |
| down | w16a8_fake | 0.07419 | 0.997298 | 0.7446 | 15.04 | 7.50 | 0.0077 | +0.000 | fixed_channel |
| down | w8a8_fake | 0.07499 | 0.997228 | 0.7544 | 15.04 | 7.50 | 0.0077 | +0.000 | fixed_channel |

## 4. A8 误差最大的 10 个模块

| layer | projection | relative_l2 | cosine | 通道集中度 | 最热 1% 通道命中率 | 偏斜度 | pattern |
|---:|---|---:|---:|---:|---:|---:|---|
| 3 | down | 0.10387 | 0.994603 | 50.56 | 0.520 | -0.006 | fixed_channel |
| 4 | down | 0.09792 | 0.995202 | 26.62 | 0.508 | -0.004 | fixed_channel |
| 29 | down | 0.09453 | 0.995552 | 14.86 | 0.582 | +0.003 | fixed_channel |
| 25 | down | 0.09325 | 0.995676 | 16.88 | 0.399 | -0.003 | transient_token |
| 27 | down | 0.09266 | 0.995732 | 15.23 | 0.524 | +0.003 | fixed_channel |
| 28 | down | 0.08782 | 0.996163 | 13.20 | 0.507 | +0.000 | fixed_channel |
| 24 | down | 0.08706 | 0.996229 | 15.63 | 0.438 | -0.008 | transient_token |
| 26 | down | 0.08640 | 0.996285 | 18.45 | 0.532 | -0.003 | fixed_channel |
| 30 | down | 0.08417 | 0.996472 | 13.60 | 0.590 | +0.010 | fixed_channel |
| 0 | down | 0.08380 | 0.996484 | 16.44 | 0.526 | -0.014 | fixed_channel |

## 5. 画像分类汇总

| pattern | 模块数 |
|---|---:|
| fixed_channel | 94 |
| transient_token | 16 |
| mild | 34 |

非对称 A8 候选模块数：**0** / 144

判定口径写在 `benchmarks/activation_quant_analysis.py:classify_outlier_pattern`：
固定通道离群要求通道集中度 ≥ sigma **且**最热 1% 通道吃下过半 token 的 absmax；
只有排除固定通道后，高 token 集中度才判为瞬时尖峰。
