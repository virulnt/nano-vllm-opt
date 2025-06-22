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

=== 2.1 文件夹结构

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

- model：用于模型结构的定义与加载，支持多种主干网络（如 CLIP、ViT、ResNet）、文本编码器（如 BERT）、Prompt Learning 等，负责模型的构建、特征提取和融合。主要内容包括：
  - make_model.py / make_model_clipreid.py：模型构建入口，根据配置自动实例化主干网络、分类头、SIE嵌入、PromptLearner 等模块，支持加载预训练权重和多分支输出。
  - clip/：包含 CLIP 相关实现，包括视觉编码器（ResNet、VisionTransformer）、文本编码器（BERT、PromptLearner）、tokenizer 及辅助工具。支持 Prompt Learning、SIE（相机/视角嵌入）、多分支分类器等机制，适配多种下游任务和数据集，是整个项目的模型定义与加载核心。

- solver：该文件夹包含训练优化器和学习率调度器的相关实现，包括标准优化器构建、prompt学习优化器、不同阶段的参数训练、以及多种学习率调度策略等，为模型训练过程中的参数优化和调度提供支持。

- pre：包含预处理将文本描述生成场景图的相关代码

- processor：封装了训练、验证和测试流程的核心调度模块，负责将模型、损失函数、优化器、数据加载等组件组织成完整的实验流程。主要内容包括：
  - processor.py：实现标准ReID任务的训练（do_train）和推理（do_inference）流程，包含训练循环、损失计算、优化器更新、模型保存与评估等。
  - processor_clipreid_stage1.py：实现CLIP-ReID第一阶段的训练流程，主要针对prompt_learner部分参数的优化。
  - processor_clipreid_stage2.py：实现CLIP-ReID第二阶段的训练流程，训练除prompt_learner外的其他部分，支持多任务评估。

- utils：为项目提供通用工具函数、评估方法、日志与输入输出等辅助功能。


=== 2.2 运行方法

1. 首先依据requirements.txt构建运行环境。如果构建失败，可以使用3080Ti服务器下的clipreid环境。
2. 进行数据集的预处理，运行 pre/SceneGraphParser/demo.py 文件，预处理数据集，将文本描述转换为场景图。
3. 训练时，需首先编辑将使用的参数配置，即编写 configs 文件夹下的配置文件，然后将该文件路径赋值给 train.py 文件中的 --config_file 参数。
4. 运行 train.py 即可开始训练。
5. 测试时同理，需首先编辑将使用的参数配置，即编写 configs 文件夹下的配置文件，然后将该文件路径赋值给 test.py 文件中的 --config_file 参数。
6. 运行 test.py 即可进行测试。
7. 无论是训练还是测试，其日志文件都将存储于新生成的 logs 文件夹下。

  - 在训练时会联网下载clip预训练模型权重到\~/.cache/clip目录下，请注意服务器网络是否正常不然会下载失败


=== 2.3 各模块代码

==== 场景图生成模块

```python 
# 这里使用的是一个外部模型进行的场景图解析，下面是一个简单的demo
def demo(sentence):
    print('Sentence:', sentence)
    # 默认的解析器.
    sng_parser.tprint(sng_parser.parse(sentence))
    print()

def main():
    demo(
        "The man is wearing a black jacket green jeans and sneakers he is wearing a black backpack."
    )
    demo(
        "This woman is wearing a purple striped short sleeved shirt black white jogging pants and pink black shoes she is also carrying a large green bag in her hands and is carrying a book bag on her back."
    )
    demo(
        "This boy is wearing a blue t shirt and black shorts he has black and white nike sneakers with black and white socks."
    )
    # demo('She is playing the piano.')  # wrong, contain "she"
    # demo('A woman is next to a piano.')  # wrong
    # demo('A woman is in front of a piano.')  # wrong
    # demo('A woman is standing next to a piano.')  # correct 

    print('Input your own sentence. Type q to quit.')
    while True:
        sent = input('> ')
        if sent.strip() == 'q':
            break
        demo(sent)
```


==== 负样本采样模块

```python 
def neg_gen(self):
    """
    生成对象交换和属性交换的负样本
    """
    neg_texts = []

    # 1. 对象交换
    rels = self.graph["relations"]
    # 以 (person, relation, object) 为三元组
    triples = []
    for rel in rels:
        subj = self.graph["entities"][rel["subject"]]["span"]
        obj = self.graph["entities"][rel["object"]]["span"]
        pred = rel["relation"]
        triples.append((subj, pred, obj))

    # 找到同一主语和关系的不同object，进行交换
    for i in range(len(triples)):
        for j in range(i + 1, len(triples)):
            if (
                triples[i][0] == triples[j][0]
                and triples[i][1] == triples[j][1]
                and triples[i][2] != triples[j][2]
            ):
                # 交换object
                t1 = self.text.replace(triples[i][2], triples[j][2])
                t2 = self.text.replace(triples[j][2], triples[i][2])
                neg_texts.append(t1.lower())
                neg_texts.append(t2.lower())

    # 2. 属性交换
    attrs = self.graph.get("attributes", [])
    attr_pairs = []
    for attr in attrs:
        obj = self.graph["entities"][attr["entity"]]["span"]
        for att in attr["attributes"]:
            attr_pairs.append((att, obj))

    # 找到不同object的属性对，进行交换
    for i in range(len(attr_pairs)):
        for j in range(i + 1, len(attr_pairs)):
            if attr_pairs[i][1] != attr_pairs[j][1]:
                # 交换属性
                # (Am, Oi) <-> (An, Oj) => (An, Oi), (Am, Oj)
                t1 = self.text.replace(attr_pairs[i][0], attr_pairs[j][0])
                t2 = self.text.replace(attr_pairs[j][0], attr_pairs[i][0])
                neg_texts.append(t1.lower())
                neg_texts.append(t2.lower())

    neg_texts = list(set(neg_texts))
    if not neg_texts:
        print(self.text)
        return self.text.lower()
    return neg_texts[0]
```

==== 三元组编码器
```python
class triple_Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = BertModel.from_pretrained("bert-base-uncased")
        self.linear = nn.Linear(768, 512)
        self.length = 5

    def forward(
        self, head_inputs, relation_inputs, tail_inputs, token_type_id, attention_mask
    ):
        text_emb = self.model(
            input_ids=head_inputs["input_ids"].reshape(-1, self.length).cuda(),
            input_ids_rel=relation_inputs["input_ids"].reshape(-1, self.length).cuda(),
            input_ids_tail=tail_inputs["input_ids"].reshape(-1, self.length).cuda(),
            token_type_ids=head_inputs["token_type_ids"]
            .reshape(-1, self.length)
            .cuda(),
            attention_mask=attention_mask,
        )

        text_emb = text_emb[0][:, 0, :].squeeze(1)
        text_emb = self.linear(text_emb)
        return text_emb
```
==== 场景图编码器模块
```python
class KnowledgeEncoder(nn.Module):
    def __init__(self, vocab_size=50000, width=512, num_layer=4, num_head=8):
        super().__init__()
        self.context_length = width
        self.vocab_size = vocab_size
        self.width = width
        self.transformer = Transformer(
            width=width, layers=num_layer, heads=num_head, attn_mask=None
        )
        self.subject_embedding = torch.nn.Embedding(self.vocab_size, self.width)
        self.rel_embedding = torch.nn.Embedding(self.vocab_size, self.width)
        self.object_embedding = torch.nn.Embedding(self.vocab_size, self.width)

    def forward(self, head_word_list, relation_word_list, tail_word_list):
        head_emb = self.subject_embedding(head_word_list)
        rel_emb = self.rel_embedding(relation_word_list)
        tail_emb = self.object_embedding(tail_word_list)
        triple_emb = head_emb + rel_emb + tail_emb
        knowledge_emb = torch.mean(triple_emb, dim=2)

        knowledge_emb = torch.mean(self.transformer(knowledge_emb), dim=1)

        return knowledge_emb
```

== 3 part2

=== 3.1 文件夹结构

- datasets：实现 T2IReID 数据集（CUHK-PEDES、ICFG-PEDES、RSTPReid 等）的类，具体实现在datasets/cuhkpedes.py等文件，基础类和构建流程见datasets/bases.py、datasets/build.py。

- model：模型结构定义与加载，是代码的核心部分，主要内容如下：
  - model/clip_model.py：CLIP相关模型实现。
  - model/clip_mm_mlp_adapter.py：多模态适配器相关实现。
  - model/objectives.py：损失函数等目标定义。
  - model/modules/：可包含如自定义模块、注意力机制等。
  - model/build.py：模型构建入口。

- pre：数据预处理相关代码，包含图像增强（pre/img_aug)和文本增强(pre/txt_aug)等，其中img_aug是论文中第四章对T2IReID数据集的图像模态进行的数据增强尝试，txt_aug是论文中的多样化文本增强模块的实现。

- processor：封装训练、验证和测试流程的核心调度模块，负责将模型、损失函数、优化器、数据加载等组件组织成完整的实验流程。

- solver：包含训练优化器和学习率调度器的相关实现，包括标准优化器构建、不同阶段的参数训练、以及多种学习率调度策略等。

- utils：为项目提供通用工具函数、评估方法、日志与输入输出等辅助功能。

- param.py：参数配置文件，定义训练/测试所需的各种参数。

- train.py / test.py：训练与测试主程序，分别用于模型训练和评估。

- data/：存放词表等辅助数据，如data/bpe_simple_vocab_16e6.txt.gz。

=== 3.2 运行方法

1. 首先依据requirements.txt构建运行环境。如果构建失败，可以使用3080Ti服务器下的clipreid环境。
2. 进行数据集的预处理，运行 pre/txt_aug/main.py文件，预处理数据集，进行多样化的文本描述增强。
3. 准备训练之前，需首先确认将要使用的参数配置,具体的参数配置run.sh有相关的示例，utils/options.py下是所有配置的说明
4. 运行 run.sh 即可开始训练。
5. 测试时同理，需首先编辑将使用的参数配置，即编写 configs 文件夹下的配置文件，然后将该文件路径赋值给 test.py 文件中的 --config_file 参数。
6. 运行 test.py 即可进行测试。
7. 无论是训练还是测试，其日志文件都将存储于新生成的 logs 文件夹下。

  - 在训练时会联网下载clip预训练模型权重到\~/.cache/clip目录下，请注意服务器网络是否正常不然会下载失败


=== 3.3 各模块代码

==== 多样化文本增强模块

```python
# 这里的文本增强使用的是langchain实现，需要自己填写openai的密钥
model = ChatOpenAI(model="gpt-4o")

prompt = ChatPromptTemplate(
    messages=[
        SystemMessagePromptTemplate(
            prompt=PromptTemplate.from_template(
            """
            You are a pedestrian re-identification expert. Please generate three different descriptions of the pedestrian based on the following templates. Describe the person's overall appearance in the image, focusing on visible attributes such as clothing, shoes, hairstyle, gender, and belongings, in a style similar to the template. If any attribute is not visible, simply leave it out. Do not add details that are not present in the image.
            Please use the following templates (randomly select three different ones):
            Wearing [clothing], the [gender] also has [hairstyle] and is carrying [belongings].
            Sporting [hairstyle], the [gender] is dressed in [clothing] and is carrying [belongings].
            With [hairstyle], the [gender] is wearing [clothing] and is also carrying [belongings].
            In [clothing] and [shoes], the [gender] is also carrying [belongings].
            The [gender] has [hairstyle] and is wearing [accessory description], [shoes], [clothing], and carrying [belongings].
            With [hairstyle], the [gender] is wearing [accessory description], [clothing], [shoes], and carrying [belongings].
            Dressed in [shoes], [accessory description], [clothing], and carrying [belongings], the [gender] has [hairstyle].
            The [gender] is wearing [accessory description], [shoes], [clothing], and carrying [belongings]. The [gender] has [hairstyle].
            Please generate three different descriptions using these templates, with each description separated by a comma.
            """
            )
        ),
        HumanMessagePromptTemplate(
            prompt=PromptTemplate.from_template("{input_description}")
        ),
    ],
    input_variables=["input_description"],
)

chain = LLMChain(prompt=prompt, llm=model, verbose=True)
```

==== 多模态适配器模块
```python
class CLIPMMMLPAdapter(CLIP):
    """Clip with a multimodal adapter"""

    def __init__(self, backbone: str = "ViT-B/16", root: str = "./data") -> None:
        # pass default arguments to the parent class
        super(CLIPMMMLPAdapter, self).__init__(backbone, root=root)

        representation_dim = self.visual.output_dim
        adapter_input_dim = representation_dim * 2
        output_dim = representation_dim
        reduction = 32
        hidden_size = adapter_input_dim // reduction

        self.mm_to_visual_mlp = nn.Sequential(
            nn.Linear(adapter_input_dim, hidden_size, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim, bias=False),
            nn.ReLU(),
        )

        self.mm_to_text_mlp = nn.Sequential(
            nn.Linear(adapter_input_dim, hidden_size, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim, bias=False),
            nn.ReLU(),
        )

    @property
    def learnable_param_names(self) -> set[str]:
        # IMPORTANT: Add the name of the learnable parameters in the model
        return set(["mm_to_visual_mlp", "mm_to_text_mlp"])

    def forward(self, images, text):
        
        text_features = self.encode_text(text)

        image_features = self.encode_image(images)
        image_features = image_features.to(torch.float32)  # [batch_size, rep_dim]
        text_features = text_features.to(torch.float32)  # [n_classes, rep_dim]

        image_features_exp = image_features.unsqueeze(1).repeat(
            1, text_features.shape[0], 1
        )  # [batch_size, n_classes, rep_dim]
        text_features_exp = text_features.unsqueeze(0).repeat(
            image_features.shape[0], 1, 1
        )  # [batch_size, n_classes, rep_dim]

        combined_features = torch.cat(
            (image_features_exp, text_features_exp), dim=2
        )  # [batch_size, n_classes, rep_dim * 2]

        ratio = 0.2

        image_adapter_output = self.mm_to_visual_mlp(combined_features)  # [batch_size, n_classes, rep_dim]
        text_adapter_output = self.mm_to_text_mlp(combined_features)  # [batch_size, n_classes, rep_dim]

        image_features_exp = (
            1 - ratio
        ) * image_features_exp + ratio * image_adapter_output  # [batch_size, n_classes, rep_dim]
        text_features_exp = (
            1 - ratio
        ) * text_features_exp + ratio * text_adapter_output  # [batch_size, n_classes, rep_dim]

        image_features_exp = image_features_exp / image_features_exp.norm(dim=-1, keepdim=True)
        text_features_exp = text_features_exp / text_features_exp.norm(dim=-1, keepdim=True)
        
        return image_features, text_features
```
== 4 visual

该文件夹用于保存实验的可视化结果及相关源码，可视化结果图均以.eps格式保存。

== 5 毕业论文

1. 毕业论文文件中保存了最终版本的pdf以及latex版本的终版论文。
2. 论文中的图均由visio绘制，保存在latex/part1和latex/part2目录下
3. 部分实验结果图保存为.eps格式，也已存放至该压缩包中。