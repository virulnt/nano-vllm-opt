#import "@preview/may:0.0.1": *
#show: may-sans
// Some other variants
// #show: may
// #show: may-serif

= 工作交接说明文档

>| 本文档将对公用百度网盘中 ./wjx/code.zip 压缩包内的所有文件进行说明。其下文件共包含两类：数据集及毕业论文代码。

== 1 数据集

- CUHK-PEDES：行人描述与搜索数据集，包含40,206张图像和13,003个身份，每个图像有约两条自然语言描述。#link("https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description")[官方链接]
- ICFG-PEDES：改进的跨领域行人描述与搜索数据集，包含54,522张图像和4,102个身份，每个身份有多个视角的图像和文本描述。#link("https://github.com/zifyloo/SSAN")[官方链接]
- RSTPReid：基于真实场景文本的行人重识别数据集，结合了视觉和文本模态，包含20,505张图像和4,101个身份。#link("https://github.com/NjtechCVLab/RSTPReid-Dataset")[官方链接]

  - 如果下载失败，可以使用3080Ti服务器下的wjx用户文件夹下的data目录的数据集。

== 2 part1

=== 1.1 文件夹结构

- config：包含defaults.py文件，定义了图片重识别模型的各种参数：
  - MODEL：模型配置，包括如骨干网络类型、设备、预训练路径、损失函数类型、Transformer设置等
  - INPUT：输入配置，包括训练/测试图像大小、数据增强概率、像素归一化值等
  - DATASETS：数据集配置，包括数据集名称、根目录等
  - DATALOADER：数据加载配置
  - SOLVER：训练求解器配置，分为两个训练阶段：
    - STAGE1：第一阶段配置，主要训练prompt_learner，包括优化器类型、学习率、预热策略等
    - STAGE2：第二阶段配置，固定prompt_learner和text_encoder，训练其他部分，包括优化器参数等
  - TEST：测试评估配置，包括批次大小、重排序选项、特征归一化设置等
  - OUTPUT_DIR：保存训练检查点和日志的输出路径

- configs：针对不同模型架构的参数设置。训练/测试时通过 --config_file 指定配置文件，未指定则用 defaults.py 默认参数。

- datasets：针对不同数据集的类实现，包括：
  - T2IReID数据集：CUHK-PEDES、ICFG-PEDES、RSTPReid
  - 行人重识别和车辆重识别数据集等：market1501、VehicleID等clipreid原始实验数据集。

- losses：包含所用损失函数的实现类。


- model：

- solver：该文件夹包含训练优化器和学习率调度器的相关实现，包括标准优化器构建、prompt学习优化器、不同阶段的参数训练、以及多种学习率调度策略等，为模型训练过程中的参数优化和调度提供支持。

- models：模型类实现，主要文件为 pw_vessel_reid/pw_vessel_v2.py，实现内容包括：
  - MLP类：多层感知机
  - SRA类：空间简化块（缩减key和value维度）
  - Attention类：多头注意力
  - Encoder类：编码器（先用SRA，再用注意力机制）
  - Decoder类：解码器（先用SRA，再用注意力机制）
  - PWBlock类：局部整体解析块（含编码器和解码器）
  - PWVesselModelV2类：通过 PWBlock 构建的模型  
    另有 apn、hpm、pvt、resnet、rag、vip 等模型架构实现。


-

- tools：包含数据加载器、优化器等工具类。

- utils：输入输出、日志等工具类。

```python
# DDPM step
def p_sample_ddpm(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor):
    eps = model(x_t, t)
    beta_t = self.betas[t][:, None, None, None]
    alpha_t = self.alphas[t][:, None, None, None]
    alpha_bar_t = self.alpha_bars[t][:, None, None, None]
    sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bars[t][:, None, None, None]
    mean = 1 / torch.sqrt(alpha_t) * (x_t - beta_t / sqrt_one_minus_alpha_bar_t * eps)
    if (t == 0).all():
        return mean
    noise = torch.randn_like(x_t)
    sigma = torch.sqrt(beta_t)
    return mean + sigma * noise
```

=== 1.2 运行方法

1. 首先依据 requirements.txt 构建运行环境。如果构建失败，可以使用 3080Ti 服务器下的 xyc_vesselreid 环境。
2. 训练时，需首先编辑将使用的参数配置，即编写 configs 文件夹下的配置文件，然后将该文件路径赋值给 train.py 文件中的 --config_file 参数。
3. 运行 train.py 即可开始训练。
4. 测试时同理，需首先编辑将使用的参数配置，即编写 configs 文件夹下的配置文件，然后将该文件路径赋值给 test.py 文件中的 --config_file 参数。
5. 运行 test.py 即可进行测试。
6. 无论是训练还是测试，其    日志文件都将存储于新生成的 logs 文件夹下。


== 3 part2

=== 2.1 文件夹结构

- config：包含 defaults.py 文件，定义了图片重识别模型的各种参数：
  - DATASET：包含数据集路径、数据集名称、图片 resize 之后的长宽、采样方法以及数据读取时的操作模式等参数。
  - DATA_AUG：用于指定数据增强的方法，包括随机擦除以及颜色增强等。
  - OPTIM：包括优化器所涉及到的一些参数，包括优化器名称、学习率等。
  - TRAIN：包含训练时的一些参数，比如最大轮次、起始轮次以及开始验证轮次等。  
    其余参数见代码注释。

- configs：针对不同模型架构的参数设置。训练/测试时通过 --config_file 指定配置文件，未指定则用 defaults.py 默认参数。

- data_manager：包含针对不同数据集的类实现，包括：
  - 视频行人重识别数据集：Mars
  - 视频船舶重识别数据集：Vessel（即 OVRD 数据集）

- losses：包含所用损失函数的实现类。

- models：模型类实现，为 DVVR 模型，主要内容如下：
  - dvvr_modules：包括去雾教师模型 dehazeformer.py、自注意力机制 self_attention.py 以及金字塔时空汇聚模块 tsfusion_module.py。
  - DVVR：DVVR 模型主类，通过实例化该类可获得 DVVR 模型对象。定义了去雾学生模型，并调用了 dvvr_modules 中的各项组件。

=== 2.2 运行方法
1. 训练时，需首先编辑将使用的参数配置，即编写 configs 文件夹下的配置文件，然后将该文件路径赋值给 train.py 文件中的 --config_file 参数。
2. 运行 train.py 即可开始训练。
3. 测试时同理，需首先编辑将使用的参数配置，即编写 configs 文件夹下的配置文件，然后将该文件路径赋值给 test.py 文件中的 --config_file 参数（主要配置模型权重存储位置）。
4. 运行 test.py 即可进行测试。
5. 无论是训练还是测试，其日志文件都将存储于新生成的 logs 文件夹下。

== 3 毕业论文

1. 毕业论文.zip文件中保存了pdf版本以及doc版本的终版论文。
2. 图片库中提供了论文中所使用的所有原图。
3. 部分图位于答辩 ppt 中，也已存放至该压缩包中。

== 4 备注

切勿删除工作交接这一目录下的resnet50.pth，该文件与VRU数据集中开源链接绑定，删除该文件会使得链接失效。