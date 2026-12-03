# 参考文献清单（已核验）

> 项目：Robustness of Deep Learning Models Under Image Corruptions
> 生成日期：2026-12-03
> 条目数：24（R01–R24）
> 配套文档：[literature_review.md](literature_review.md)（内容评述） · [research_gaps.md](research_gaps.md)（研究缺口）

---

## 1. 这份清单是怎么产生的

**核心原则（PROJECT_RULES.md 规则 4、12）：元数据不得凭记忆填写，必须从一手来源取回并留下可复核的痕迹。**

因此本清单不是"我回忆+手打"的，而是：

1. `scripts/02_verify_refs.py` 对每个候选标题向 **arXiv API** 按标题短语检索，取回标题、全部作者、首次提交日期、摘要、DOI、journal-ref；
2. 同时对 **OpenAlex API** 检索，取回发表venue、年份、出版社 DOI、被引数；
3. 脚本用标题相似度做一致性校验（阈值 0.82），不足则标 `needs_manual_verification` 而不是硬凑；
4. ArcXiv 的 `comment` 字段常由**作者本人**写明录用会议，这在本文中被当作**一手证据**使用；
5. 会议/出版社 DOI 再用 **Crossref** 复核（例如 R13）；
6. 官方代码仓库用 **GitHub API** 逐个确认存在性、star 数与许可证；
7. 原始查询结果全部保留在 `results/references_raw.json`，任何人可复核。

**关键设计：脚本只产出事实，不产出判断。** 本文件中的"置信度"与"我的评价"来自人工判断，且明确标注。

---

## 2. 置信度定义

| 等级 | 含义 | 判定标准 |
|---|---|---|
| **高** | 可放心引用 | arXiv 元数据匹配（相似度 ≥ 0.99）**且** venue 有出版社 DOI 或 arXiv `comment`/`journal_ref` 的**作者自述**佐证 |
| **中** | 可引用，但 venue 建议再核一次 | arXiv 元数据匹配，但 venue 仅来自书目数据库交叉记录，或只能靠社区通行记录 |
| **待核实** | 不得写入报告 | 任何字段未能从可访问来源确认 |

> **为什么 venue 会"中"**：ICLR 2014/2015 没有 DOI，DBLP 在本机被反爬拦截，OpenAlex 免费额度在本次会话中途耗尽，Semantic Scholar 限流（429）。这是**取证条件的限制**，不是论文本身的问题。

---

## 3. 总表

| 编号 | 标题 | 第一作者 | 年份 | 发表venue | DOI / arXiv | 官方仓库 | 置信度 |
|---|---|---|---|---|---|---|---|
| R01 | Intriguing properties of neural networks | Szegedy | 2014 | ICLR | arXiv:1312.6199 | 未检索 | 中 |
| R02 | Explaining and Harnessing Adversarial Examples | Goodfellow | 2015 | ICLR | arXiv:1412.6572 | 未检索 | 中 |
| R03 | Towards Deep Learning Models Resistant to Adversarial Attacks | Madry | 2018 | ICLR | arXiv:1706.06083 | 未检索 | 高 |
| R04 | Benchmarking Neural Network Robustness to Common Corruptions and Perturbations | Hendrycks | 2019 | ICLR | arXiv:1903.12261 | `hendrycks/robustness` | 高 |
| R05 | ImageNet-trained CNNs are biased towards texture… | Geirhos | 2019 | ICLR (oral) | arXiv:1811.12231 | 未检索 | 高 |
| R06 | On Robustness and Transferability of Convolutional Neural Networks | Djolonga | 2021 | CVPR | 10.1109/CVPR46437.2021.01619 / arXiv:2007.08558 | 未检索 | 高 |
| R07 | RobustBench: a standardized adversarial robustness benchmark | Croce | 2021 | NeurIPS Datasets & Benchmarks | arXiv:2010.09670 | `RobustBench/robustbench` | 高 |
| R08 | Measuring Robustness to Natural Distribution Shifts in Image Classification | Taori | 2020 | NeurIPS | arXiv:2007.00644 | 未检索 | 中 |
| R09 | The Many Faces of Robustness | Hendrycks | 2021 | ICCV | 10.1109/ICCV48922.2021.00823 / arXiv:2006.16241 | `hendrycks/imagenet-r` | 高 |
| R10 | WILDS: A Benchmark of in-the-Wild Distribution Shifts | Koh | 2021 | ICML | arXiv:2012.07421 | `p-lambda/wilds` | 中 |
| R11 | Do ImageNet Classifiers Generalize to ImageNet? | Recht | 2019 | ICML | arXiv:1902.10811 | 未检索 | 中 |
| R12 | A Simple Way to Make Neural Networks Robust Against Diverse Image Corruptions | Rusak | 2020 | ECCV (oral) | 10.1007/978-3-030-58580-8_4 / arXiv:2001.06057 | 未检索到官方 | 高 |
| R13 | AutoAugment: Learning Augmentation Strategies From Data | Cubuk | 2019 | CVPR | 10.1109/CVPR.2019.00020 | 未检索到官方 | 高 |
| R14 | RandAugment | Cubuk | 2020 | CVPR Workshops | 10.1109/CVPRW50498.2020.00359 / arXiv:1909.13719 | 未检索到官方 | 高 |
| R15 | A Fourier Perspective on Model Robustness in Computer Vision | Yin | 2019 | NeurIPS | arXiv:1906.08988 | 仅第三方实现 | 高 |
| R16 | mixup: Beyond Empirical Risk Minimization | Zhang | 2018 | ICLR | arXiv:1710.09412 | `facebookresearch/mixup-cifar10` | 高 |
| R17 | Manifold Mixup | Verma | 2019 | ICML | arXiv:1806.05236 | `vikasverma1077/manifold_mixup` | 高 |
| R18 | CutMix | Yun | 2019 | ICCV | 10.1109/ICCV.2019.00612 / arXiv:1905.04899 | `clovaai/CutMix-PyTorch` | 高 |
| R19 | On Mixup Training: Improved Calibration and Predictive Uncertainty | Thulasidasan | 2019 | NeurIPS | arXiv:1905.11001 | 未检索 | 高 |
| R20 | AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty | Hendrycks | 2020 | ICLR | arXiv:1912.02781 | `google-research/augmix` | 中 |
| R21 | On Calibration of Modern Neural Networks | Guo | 2017 | ICML | arXiv:1706.04599 | 第三方：`gpleiss/temperature_scaling` | 高 |
| R22 | Can You Trust Your Model's Uncertainty? | Ovadia | 2019 | NeurIPS | arXiv:1906.02530 | 未检索 | 高 |
| R23 | Revisiting the Calibration of Modern Neural Networks | Minderer | 2021 | NeurIPS | arXiv:2106.07998 | 未检索 | 高 |
| R24 | A Baseline for Detecting Misclassified and Out-of-Distribution Examples | Hendrycks | 2017 | ICLR | arXiv:1610.02136 | 未检索 | 高 |

> "年份"一列取**发表年份**（会议年份），不是 arXiv 预印本年。两者常常不同，容易混淆：
> 例如 R01 预印本 2013 年 12 月、R11 预印本 2019 年 2 月、R02 预印本 2014 年 12 月。
> OpenAlex 对多数条目返回的是**预印本年**，这正是核验脚本把 `year_mismatch` 标记出来的原因。

---

## 4. 逐条明细

### R01
- **标题**：Intriguing properties of neural networks
- **作者**：Christian Szegedy; Wojciech Zaremba; Ilya Sutskever; Joan Bruna; Dumitru Erhan; Ian Goodfellow; Rob Fergus
- **年份**：2014（会议） / 预印本 2013-12-21
- **venue**：ICLR（会议归属未取得一手页面）
- **地址**：https://arxiv.org/abs/1312.6199 （核验版本 v4）
- **官方仓库**：未检索
- **置信度**：中 —— arXiv 字段全部核实；venue 仅有社区通行记录
- **核验方式**：arXiv API 标题检索（相似度 1.0）；OpenAlex 命中但记为 preprint

### R02
- **标题**：Explaining and Harnessing Adversarial Examples
- **作者**：Ian J. Goodfellow; Jonathon Shlens; Christian Szegedy
- **年份**：2015（会议） / 预印本 2014-12-20
- **venue**：ICLR（同上）
- **地址**：https://arxiv.org/abs/1412.6572 （v3）
- **官方仓库**：未检索
- **置信度**：中

### R03
- **标题**：Towards Deep Learning Models Resistant to Adversarial Attacks
- **作者**：Aleksander Madry; Aleksandar Makelov; Ludwig Schmidt; Dimitris Tsipras; Adrian Vladu
- **年份**：2018 / 预印本 2017-06-19
- **venue**：ICLR 2018
- **地址**：https://arxiv.org/abs/1706.06083 （v4）
- **venue 证据**：arXiv `comment` 字段 = `ICLR'18`（作者自述，一手）
- **官方仓库**：未检索
- **置信度**：高

### R04 ⭐ 本项目地基
- **标题**：Benchmarking Neural Network Robustness to Common Corruptions and Perturbations
- **作者**：Dan Hendrycks; Thomas Dietterich
- **年份**：2019 / 预印本 2019-03-28
- **venue**：ICLR 2019（camera-ready）
- **地址**：https://arxiv.org/abs/1903.12261 （v1）
- **venue 证据**：arXiv `comment` = `ICLR 2019 camera-ready; datasets available at https://github.com/hendrycks/robustness ; this article supersedes arXiv:1807.01697`
- **官方仓库**：`hendrycks/robustness` — 已核验存在，**Apache-2.0**，1175 stars，最后 push 2022-08-24
- **数据集**：CIFAR-10-C / CIFAR-100-C 官方发布于 Zenodo record **2535967**（CC BY 4.0），本机被 DNS 阻断
- **置信度**：高

### R05
- **标题**：ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness
- **作者**：Robert Geirhos; Patricia Rubisch; Claudio Michaelis; Matthias Bethge; Felix A. Wichmann; Wieland Brendel
- **年份**：2019 / 预印本 2018-11-29
- **venue**：ICLR 2019 (oral)
- **地址**：https://arxiv.org/abs/1811.12231 （v3）
- **venue 证据**：arXiv `comment` = `Accepted at ICLR 2019 (oral)`
- **官方仓库**：未检索
- **置信度**：高

### R06
- **标题**：On Robustness and Transferability of Convolutional Neural Networks
- **作者**：Josip Djolonga; Jessica Yung; Michael Tschannen; Rob Romijnders; Lucas Beyer; Alexander Kolesnikov; Joan Puigcerver; Matthias Minderer; Alexander D'Amour; Dan Moldovan; Sylvain Gelly; Neil Houlsby; Xiaohua Zhai; Mario Lucic（14 人）
- **年份**：2021 / 预印本 2020-07-16
- **venue**：CVPR 2021
- **地址**：https://arxiv.org/abs/2007.08558 （v2）· DOI: https://doi.org/10.1109/CVPR46437.2021.01619
- **venue 证据**：arXiv `comment` = `Accepted at CVPR 2021` + 出版社 DOI
- **官方仓库**：未检索
- **置信度**：高

### R07
- **标题**：RobustBench: a standardized adversarial robustness benchmark
- **作者**：Francesco Croce; Maksym Andriushchenko; Vikash Sehwag; Edoardo Debenedetti; Nicolas Flammarion; Mung Chiang; Prateek Mittal; Matthias Hein
- **年份**：2021 / 预印本 2020-10-19
- **venue**：NeurIPS 2021 Datasets and Benchmarks Track
- **地址**：https://arxiv.org/abs/2010.09670 （v3）
- **venue 证据**：arXiv `comment` = `The camera-ready version accepted at the NeurIPS'21 Datasets and Benchmarks Track: 120+ evaluations, 80+ models, 7 leaderboards…`
- **官方仓库**：`RobustBench/robustbench` — 已核验，793 stars，描述明确写 `[NeurIPS 2021 Benchmarks and Datasets Track]`
- **置信度**：高

### R08
- **标题**：Measuring Robustness to Natural Distribution Shifts in Image Classification
- **作者**：Rohan Taori; Achal Dave; Vaishaal Shankar; Nicholas Carlini; Benjamin Recht; Ludwig Schmidt
- **年份**：2020 / 预印本 2020-07-01
- **venue**：NeurIPS 2020
- **地址**：https://arxiv.org/abs/2007.00644 （v2）
- **venue 证据**：OpenAlex 记为 conference-paper / neural information processing systems, 2020
- **官方仓库**：未检索
- **置信度**：中（venue 来自书目数据库，非作者自述）

### R09
- **标题**：The Many Faces of Robustness: A Critical Analysis of Out-of-Distribution Generalization
- **作者**：Dan Hendrycks; Steven Basart; Norman Mu; Saurav Kadavath; Frank Wang; Evan Dorundo; Rahul Desai; Tyler Zhu; Samyak Parajuli; Mike Guo; Dawn Song; Jacob Steinhardt; Justin Gilmer（13 人）
- **年份**：2021 / 预印本 2020-06-29
- **venue**：ICCV 2021
- **地址**：https://arxiv.org/abs/2006.16241 （v3）· DOI: https://doi.org/10.1109/ICCV48922.2021.00823
- **venue 证据**：arXiv `comment` = `ICCV 2021; Datasets, code, and models available at https://github.com/hendrycks/imagenet-r` + 出版社 DOI
- **官方仓库**：`hendrycks/imagenet-r` — 已核验，MIT，287 stars
- **置信度**：高

### R10
- **标题**：WILDS: A Benchmark of in-the-Wild Distribution Shifts
- **作者**：Pang Wei Koh; Shiori Sagawa; Henrik Marklund; Sang Michael Xie; Marvin Zhang; Akshay Balsubramani; Weihua Hu; Michihiro Yasunaga; Richard Lanas Phillips; Irena Gao; Tony Lee; Etienne David; Ian Stavness; Wei Guo; Berton A. Earnshaw; Imran S. Haque; Sara Beery; Jure Leskovec; Anshul Kundaje; Emma Pierson; Sergey Levine; Chelsea Finn; Percy Liang（23 人）
- **年份**：2021 / 预印本 2020-12-14
- **venue**：ICML 2021
- **地址**：https://arxiv.org/abs/2012.07421 （v3）
- **venue 证据**：OpenAlex conference-paper / International Conference on Machine Learning, 2021
- **官方仓库**：`p-lambda/wilds` — 已核验，MIT，606 stars
- **置信度**：中

### R11
- **标题**：Do ImageNet Classifiers Generalize to ImageNet?
- **作者**：Benjamin Recht; Rebecca Roelofs; Ludwig Schmidt; Vaishaal Shankar
- **年份**：2019 / 预印本 2019-02-13
- **venue**：ICML 2019
- **地址**：https://arxiv.org/abs/1902.10811 （v2）
- **venue 证据**：OpenAlex conference-paper / ICML, 2019
- **官方仓库**：未检索
- **置信度**：中

### R12 ⭐ 要复现的基线
- **标题**：A Simple Way to Make Neural Networks Robust Against Diverse Image Corruptions
- **作者**：Evgenia Rusak; Lukas Schott; Roland S. Zimmermann; Julian Bitterwolf; Oliver Bringmann; Matthias Bethge; Wieland Brendel
- **年份**：2020 / 预印本 2020-01-16
- **venue**：ECCV 2020 (oral)
- **地址**：https://arxiv.org/abs/2001.06057 （v5）· DOI: https://doi.org/10.1007/978-3-030-58580-8_4
- **venue 证据**：arXiv `comment` = `Oral presentation at the European Conference for Computer Vision (ECCV 2020)` + 出版社 DOI
- **官方仓库**：**未检索到官方仓库**（GitHub 搜索未命中）
- **置信度**：高

### R13
- **标题**：AutoAugment: Learning Augmentation Strategies From Data
- **作者**：Ekin D. Cubuk; Barret Zoph; Dandelion Mané; Vijay Vasudevan; Quoc V. Le
- **年份**：2019
- **venue**：CVPR 2019
- **地址**：DOI: https://doi.org/10.1109/CVPR.2019.00020
- **核验方式**：**Crossref DOI 元数据**（标题、venue `2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)`、作者、出版年 2019-06、出版社 IEEE）
- **注意**：arXiv 上**没有**与之标题完全匹配的版本（检索 `ti:"AutoAugment: Learning Augmentation Strategies From Data"` 返回 not_found）。该工作的 arXiv 版标题为 `…Learning Augmentation Policies from Data`，与 CVPR 正式版标题不同。**这就是"不要凭记忆写标题"的典型例子。**
- **官方仓库**：**未检索到官方仓库**（GitHub 搜索返回的是 PaddleClas 等第三方实现）
- **置信度**：高
- **作者名单来源**：Crossref（非 arXiv）

### R14
- **标题**：RandAugment: Practical Automated Data Augmentation with a Reduced Search Space
- **作者**：Ekin D. Cubuk; Barret Zoph; Jonathon Shlens; Quoc V. Le
- **年份**：2020 / 预印本 2019-09-30
- **venue**：CVPR Workshops 2020
- **地址**：https://arxiv.org/abs/1909.13719 （v2）· DOI: https://doi.org/10.1109/CVPRW50498.2020.00359
- **官方仓库**：**未检索到官方仓库**；`timm`（huggingface/pytorch-image-models）中有第三方实现
- **置信度**：高

### R15 ⚠️ 影响我们 RQ2 定位的论文
- **标题**：A Fourier Perspective on Model Robustness in Computer Vision
- **作者**：Dong Yin; Raphael Gontijo Lopes; Jonathon Shlens; Ekin D. Cubuk; Justin Gilmer
- **年份**：2019 / 预印本 2019-06-21
- **venue**：NeurIPS 2019
- **地址**：https://arxiv.org/abs/1906.08988 （v3）
- **venue 证据**：arXiv `comment` = `NeurIPS 2019`
- **官方仓库**：未检索到官方；存在第三方实现 `gatheluck/FourierHeatmap`（75 stars，**非官方**）
- **置信度**：高

### R16
- **标题**：mixup: Beyond Empirical Risk Minimization
- **作者**：Hongyi Zhang; Moustapha Cisse; Yann N. Dauphin; David Lopez-Paz
- **年份**：2018 / 预印本 2017-10-25
- **venue**：ICLR 2018
- **地址**：https://arxiv.org/abs/1710.09412 （v2）
- **venue 证据**：arXiv `comment` = `ICLR camera ready version. Changes vs V1: fix repo URL; add ablation studies; add mixup + dropout etc`
- **官方仓库**：`facebookresearch/mixup-cifar10` — 已核验，1193 stars，GitHub 许可证字段为 `NOASSERTION`（未识别标准许可证，**使用前需查仓库 LICENSE 原文**）
- **置信度**：高

### R17
- **标题**：Manifold Mixup: Better Representations by Interpolating Hidden States
- **作者**：Vikas Verma; Alex Lamb; Christopher Beckham; Amir Najafi; Ioannis Mitliagkas; Aaron Courville; David Lopez-Paz; Yoshua Bengio（8 人）
- **年份**：2019 / 预印本 2018-06-13
- **venue**：ICML 2019
- **地址**：https://arxiv.org/abs/1806.05236 （v7）
- **venue 证据**：arXiv `comment` = `To appear in ICML 2019`
- **官方仓库**：`vikasverma1077/manifold_mixup` — 已核验，494 stars，描述写 `Code for reproducing Manifold Mixup results (ICML 2019)`
- **置信度**：高

### R18
- **标题**：CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features
- **作者**：Sangdoo Yun; Dongyoon Han; Seong Joon Oh; Sanghyuk Chun; Junsuk Choe; Youngjoon Yoo
- **年份**：2019 / 预印本 2019-05-13
- **venue**：ICCV 2019 (oral)
- **地址**：https://arxiv.org/abs/1905.04899 （v2）· DOI: https://doi.org/10.1109/ICCV.2019.00612
- **venue 证据**：arXiv `comment` = `Accepted at ICCV 2019 (oral talk). 14 pages, 5 figures` + 出版社 DOI
- **官方仓库**：`clovaai/CutMix-PyTorch` — 已核验，**MIT**，1252 stars
- **置信度**：高

### R19
- **标题**：On Mixup Training: Improved Calibration and Predictive Uncertainty for Deep Neural Networks
- **作者**：Sunil Thulasidasan; Gopinath Chennupati; Jeff Bilmes; Tanmoy Bhattacharya; Sarah Michalak
- **年份**：2019 / 预印本 2019-05-27
- **venue**：NeurIPS 2019
- **地址**：https://arxiv.org/abs/1905.11001 （v5）
- **venue 证据**：arXiv `comment` = `NeurIPS 2019`
- **注意**：OpenAlex 匹配到的是 OSTI 技术报告副本（DOI 10.2172/1525811），**不是** NeurIPS 正式版；此处以 arXiv 作者自述为准
- **官方仓库**：未检索
- **置信度**：高

### R20 ⭐ 核心基线
- **标题**：AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty
- **作者**：Dan Hendrycks; Norman Mu; Ekin D. Cubuk; Barret Zoph; Justin Gilmer; Balaji Lakshminarayanan
- **年份**：2020（会议） / 预印本 2019-12-05
- **venue**：ICLR 2020 —— **置信度中**
- **地址**：https://arxiv.org/abs/1912.02781 （v2）
- **venue 证据状况**：arXiv `comment` 只写了代码地址（`Code available at https://github.com/google-research/augmix`），**未写录用会议**；OpenAlex 返回的是 arXiv 预印本记录（2019）。ICLR 2020 的归属来自社区通行记录，本会话未能取得 OpenReview/会议官网一手页面（OpenReview 检索未命中该条、DBLP 被反爬、Semantic Scholar 限流）。
- **官方仓库**：`google-research/augmix` — 已核验，**Apache-2.0**，994 stars
- **相关仓库**：`google-research/robustness_metrics` — 已核验，Apache-2.0，475 stars（同一实验室的另一鲁棒性代码库，内容本会话未核对）
- **置信度**：中

### R21
- **标题**：On Calibration of Modern Neural Networks
- **作者**：Chuan Guo; Geoff Pleiss; Yu Sun; Kilian Q. Weinberger
- **年份**：2017 / 预印本 2017-06-14
- **venue**：ICML 2017
- **地址**：https://arxiv.org/abs/1706.04599 （v2）
- **venue 证据**：arXiv `comment` = `ICML 2017` + OpenAlex ICML 2017
- **官方仓库**：作者未发布官方代码；广泛使用的是第三方实现 `gpleiss/temperature_scaling`（**已核验存在，MIT，1182 stars，但不是官方仓库**）
- **置信度**：高

### R22
- **标题**：Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift
- **作者**：Yaniv Ovadia; Emily Fertig; Jie Ren; Zachary Nado; D Sculley; Sebastian Nowozin; Joshua V. Dillon; Balaji Lakshminarayanan; Jasper Snoek（9 人）
- **年份**：2019 / 预印本 2019-06-06
- **venue**：NeurIPS 2019
- **地址**：https://arxiv.org/abs/1906.02530 （v2）
- **venue 证据**：arXiv `comment` = `Advances in Neural Information Processing Systems, 2019`
- **官方仓库**：未检索
- **置信度**：高

### R23
- **标题**：Revisiting the Calibration of Modern Neural Networks
- **作者**：Matthias Minderer; Josip Djolonga; Rob Romijnders; Frances Hubis; Xiaohua Zhai; Neil Houlsby; Dustin Tran; Mario Lucic（8 人）
- **年份**：2021 / 预印本 2021-06-15
- **venue**：NeurIPS 2021
- **地址**：https://arxiv.org/abs/2106.07998 （v2）
- **venue 证据**：arXiv `comment` = `35th Conference on Neural Information Processing Systems (NeurIPS 2021)`
- **官方仓库**：未检索
- **置信度**：高

### R24
- **标题**：A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks
- **作者**：Dan Hendrycks; Kevin Gimpel
- **年份**：2017 / 预印本 2016-10-07
- **venue**：ICLR 2017
- **地址**：https://arxiv.org/abs/1610.02136 （v3）
- **venue 证据**：arXiv `journal_ref` = `International Conference on Learning Representations 2017` + `comment` = `Published as a conference paper at ICLR 2017`
- **官方仓库**：未检索
- **置信度**：高

---

## 5. 未能核实 / 存疑事项（必须如实披露）

| 编号 | 事项 | 现状 | 影响 |
|---|---|---|---|
| U1 | R01 的 ICLR 2014 归属 | 无一手机会议页面 | 中：引用时可写 ICLR 2014 但建议标注 |
| U2 | R02 的 ICLR 2015 归属 | 同上 | 中 |
| U3 | R20 的 ICLR 2020 归属 | 同上 | **较高**：R20 是我们核心基线，venue 写错很难看 |
| U4 | R12/R13/R14/R15 的官方代码 | GitHub 搜索未命中 | 低：已如实写"未检索到"，不等于"未发布" |
| U5 | R08/R10/R11 的 venue | 仅书目数据库交叉记录 | 低 |
| U6 | 全部论文的**具体实验数值** | 本清单只记录元数据，未逐篇核对表格数值 | 高：文献综述中凡涉及数字均限定在摘要范围内 |

**关于 U1–U3 的建议**：这三条都是被引次数极高、归属广为人知的工作。若要做成正式报告，建议在 T2 的后续补一次
`https://openreview.net` 站内检索或学校图书馆的 Web of Science 查询。**在补上之前，报告里应写"venue 依据社区通行记录"而不是直接断言。**

---

## 6. 官方代码仓库核验结果汇总

| 仓库 | 对应论文 | 许可证 | stars | 状态 |
|---|---|---|---|---|
| `hendrycks/robustness` | R04（CIFAR-10-C / ImageNet-C） | Apache-2.0 | 1175 | ✅ 已核验 |
| `hendrycks/imagenet-r` | R09（Many Faces 数据集） | MIT | 287 | ✅ 已核验 |
| `google-research/augmix` | R20（AugMix） | Apache-2.0 | 994 | ✅ 已核验 |
| `google-research/robustness_metrics` | 同实验室鲁棒性代码库 | Apache-2.0 | 475 | ✅ 已核验（内容未核对） |
| `facebookresearch/mixup-cifar10` | R16（mixup） | NOASSERTION | 1193 | ✅ 存在，⚠️ 许可证需查原文 |
| `clovaai/CutMix-PyTorch` | R18（CutMix） | MIT | 1252 | ✅ 已核验 |
| `vikasverma1077/manifold_mixup` | R17（Manifold Mixup） | 未记录 | 494 | ✅ 已核验 |
| `RobustBench/robustbench` | R07（RobustBench） | 未记录 | 793 | ✅ 已核验 |
| `p-lambda/wilds` | R10（WILDS） | MIT | 606 | ✅ 已核验 |
| `gpleiss/temperature_scaling` | R21（**第三方**，非官方） | MIT | 1182 | ✅ 存在，⚠️ 非官方 |
| `gatheluck/FourierHeatmap` | R15（**第三方**，非官方） | 未记录 | 75 | ✅ 存在，⚠️ 非官方 |

> **对项目的直接用途**：R04 的 `hendrycks/robustness`（Apache-2.0）是 T3 要 vendor 的腐蚀代码来源；
> R20 的 `google-research/augmix`（Apache-2.0）是 T6 复现 AugMix 的参考实现（TensorFlow，需移植到 PyTorch）。
> 两者都是 Apache-2.0，**可安全复用，但必须写 `THIRD_PARTY_NOTICES.md` 做归属声明**。

---

## 7. 如何自行复现本清单的核验

```powershell
# 重新跑一遍元数据核验（约 2-3 分钟，遵守 arXiv 的 3 秒请求间隔）
.\.venv\Scripts\python.exe scripts\02_verify_refs.py

# 只查某个主题（1=鲁棒性 2=基准 3=增强 4=MixUp 5=AugMix 6=校准）
.\.venv\Scripts\python.exe scripts\02_verify_refs.py --topics 4 5

# 原始结果
type results\references_raw.json
```

对每个条目，脚本会打印 `status`、标题相似度、arXiv ID 与 OpenAlex 的 venue/年份，并给出交叉核对 flags。
若某条 `status != ok`，说明标题匹配失败，**该条不得直接使用**。
