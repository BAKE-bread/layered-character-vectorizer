# 纸形 PaperCut · Layered Character Vectorizer

面向单角色动漫立绘、视觉小说角色图与轮廓清晰的插画，自动剥离背景并消融线稿，将原画重构为**无五官、无描边、纯色长直边多边形构成的分层 SVG 矢量稿**。全部模型与几何计算均在本机离线运行，不上传图像，也不修改原始输入文件。欢迎使用 Fanart、OC 等二次元插画尝试本工具。

![界面预览](./assets/docs/screenshot.jpg)

---

## 技术边界说明：非生成式 AI 绘图工具（Non-Generative Vectorizer）

为避免与「AI 绘图 / AI 重绘」概念混淆，以下明确说明本工具的技术边界：

- **不是文生图（text2img）或图生图（img2img）**：本项目**不包含**扩散模型（Diffusion）、自回归图像生成模型、多模态大语言模型（MLLM）或风格 LoRA。它不会凭空生成像素、不会续画或脑补新内容，也不会套用他人画风进行「重绘」。
- **零云端上传与零训练**：所有处理均在本地离线完成，用户输入图像仅用于当次矢量几何转换，不会上传至任何服务器，也不会用于任何模型训练或微调。
- **核心原理 = 本地语义选区 + 确定性计算几何**：
  1. **判别式区域分割（相当于自动魔棒选区）**：仅轻量级本地视觉分割与骨骼关键点模型识别「哪片像素属于前景、头发、面部、上装、下装或配饰」，模型不输出任何生成图像。
  2. **确定性几何与配色求解**：后续全部步骤均由纯数学与计算几何完成——线稿消融、频域 L0 结构平滑、闭合线稿盆地分面、共享边拓扑保真直边简化，以及离散色阶邻接对比度求解。
- **溯源严格忠于原画**：输出 SVG 中的每一条折面边界与每一块基础颜色，均直接提炼自用户输入的原始作品，本质上是面向平面设计与矢量编辑的**自动化剪纸风格矢量化工具**。

---

## 解决的问题与输出产物

传统自动矢量化工具（像素追踪或均匀超像素分割）处理角色插画时，容易把黑色描边、排扣、细碎衣褶和五官原样描成杂乱的弯曲路径，且导出文件是扁平堆叠的碎片，在 Illustrator、Figma 或网页端难以按部件修改。

本工具针对**前后景分离清晰的单个角色插画（透明底 PNG/WebP，或纯色/简明背景立绘）**，输出以下结构化产物：

- **真分层彩色 SVG (`*.svg`)**：全部路径均为纯色直边多边形（`M...L...Z`），相邻色块共享精确几何顶点（无裂缝、无重叠），并按由后到前的绘制顺序归入 8 个标准语义图层组：
  `layer-back-hair`、`layer-lower-garment`、`layer-legwear-footwear`、`layer-torso-upper`、`layer-limbs-skin`、`layer-face`、`layer-front-hair`、`layer-accessories`。
- **同构中性结构底稿 (`*-neutral.svg`)**：与彩色成稿逐顶点共享完全一致的多边形网格，以灰阶呈现主辅折面关系，便于脱离色彩干扰检查造型构成。
- **超采样抗锯齿预览图 (`*.png`)** 与结构清单 (`*-manifest.json`)。

内置三档风格预设，同一角色在缓存语义后可秒级切换：

- **`standard`（标准）**：均衡折面与配饰（约 35–55 个色面），保留发型、服饰主辅折面与发结、眼镜、领巾、手持物等标志性配饰。
- **`detailed`（精细）**：保留更丰富的裙褶、发束明暗与局部装饰层次（约 60–85 个色面）。
- **`puzzle`（谜题）**：面向「角色剪影竞猜 / 极简海报」的大尺度色面构图，省略次级衣褶和同材质折面，在源图具备足够色差与面积支持时保留第二主材质面。

---

## 快速开始

### 1. 环境准备

项目需要 Python 3.10+。推荐在独立虚拟环境中安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

首次执行 `run.bat`、运行 `lcvg serve` / `render`，或直接执行以下命令，系统会自动下载与当前版本匹配的视觉模型并校验 SHA-256 哈希与目录结构（支持 `HF_ENDPOINT` 与 `hf-mirror.com` 自动回退；纯离线环境可加 `--offline` 或设置 `LCVG_OFFLINE=1`）：

```powershell
.\.venv\Scripts\python.exe -m lcvg models
```

也可以随时检查本地权重哈希完整性与 GPU/CPU 推理设备：

```powershell
.\.venv\Scripts\python.exe -m lcvg check --verify
```

模型明细与上游许可说明详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

### 2. 启动本地交互工作台（推荐）

Windows 环境可直接双击 `run.bat`，或在终端执行：

```powershell
.\.venv\Scripts\python.exe -m lcvg serve --port 7870
```

启动后浏览器自动打开 `http://127.0.0.1:7870/`。工作台提供：
- **樱纸 / 极简墨白**两套界面主题切换；
- **标准 / 精细 / 谜题**三档秒级重算，自动保留各档改色与图层显隐状态；
- 点击色面或色板支持**同色联动 / 仅改此块**调色、撤销与默认配色还原；
- 左侧 4 个快速示例槽支持点击「更换」或直接拖入本地图片自定义替换与恢复默认；
- 支持导出完整分层 SVG、仅可见层 SVG、PNG 预览，以及一键写入本地 `output/` 目录。

### 3. 命令行单图与批量渲染

渲染单张角色图（支持 `--preset standard|detailed|puzzle`、`--transparent` 透明背景等参数）：

```powershell
.\.venv\Scripts\python.exe -m lcvg render path\to\character.png -o output\demo --preset standard
```

只读批量渲染多张角色并自动生成横向对比总览图（`comparison_montage.jpg`）：

```powershell
.\.venv\Scripts\python.exe -m lcvg batch path\to\char1.png path\to\char2.png -o output\batch_demo --presets standard detailed puzzle
```

运行自动化测试：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 核心算法流水线

1. **前景提取与线稿消融 (`lcvg/preprocess.py`)**：优先读取原图 Alpha 通道并对透明留白执行自适应 ROI 尺度归一化；无透明通道时调用本地 `AnimeSeg` 提取角色主体并剔除孤立杂物与弯曲手臂/腰侧围出的封闭负空间；通过形态学闭合差识别细暗线稿（保留深色头发与深色衣料本体），进行净色修补与频域 L0 结构平滑。
2. **双尺度部件语义与空白脸构造 (`lcvg/semantics.py`)**：结合服饰解析（`SegFormer-B2`）、133 点全身姿态（`DWPose`）、头部自适应裁剪动漫解析（`Anime-Face-Segmentation`）与可选 `SAM 2.1` 边缘贴合，构造单一无五官静面，保留锐利前发刘海与跨鼻梁眼镜框，在颌线收窄处分离颈部阴影面，并经反周期纹理过滤保留高对比配饰。
3. **闭合线稿盆地与主辅平面切分 (`lcvg/facets.py`)**：在服饰与鞋袜层内提取具备足够厚度的闭合线稿盆地（使白袜与白衬裙、蓬袖与衣身保持独立），滤除狭窄蕾丝花边；大面积衣身、裙摆与发块按明暗分布、放射裙褶或姿态轴线切分为方向明确的平面。
4. **共享边直边多边形化 (`lcvg/geometry.py`)**：从二维区域标签提取单位网格共享有向边，构造包含画布背景的拓扑覆盖（`PlanarCoverage`），通过 `GEOS coverage_simplify` 同步简化外轮廓与内部共边，配合短边楔形折叠与近共线度二顶点消除，生成无裂缝、无重叠的长直边多边形。
5. **角色色板与邻接对比度求解 (`lcvg/palette.py`、`lcvg/svg_export.py`)**：在 CIELAB 空间提炼共享材质色族与离散明暗色阶，统一肌肤冷暖，并为跨部件相邻近色块（如白手套贴白袖、白袜贴浅色裙面）沿色阶施加受控对比度分离，最终按 8 层绘制顺序序列化为标准 `<g>` 分层 SVG。

---

## 本地目录结构

- `lcvg/`：核心矢量引擎、命令行入口与本地工作台服务。
- `web/`：工作台前端静态资源（纯原生 HTML/CSS/JS，无外部构建依赖）。
- `tests/`：预处理、拓扑几何、抽象保真、色板优化与 HTTP API 自动化测试。
- `models/`：本地离线视觉模型权重（默认忽略，不纳入仓库版本控制）。
- `work/`：按输入图像 SHA-256 隔离的本地感知缓存与自定义示例槽配置（默认忽略）。
- `output/`：命令行与工作台导出的 SVG / PNG / 清单产物（默认忽略）。
