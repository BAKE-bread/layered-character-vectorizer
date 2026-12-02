# 层构 · 分层角色多边形矢量生成器 (Layered Character Vector Generator)

面向单角色动漫立绘、视觉小说角色图与轮廓清晰的插画，自动剥离背景并消融线稿，将人物重构为**无五官、无描边、纯色长直边多边形构成的分层 SVG 矢量稿**。全部模型与计算均在本机离线完成，不上传图像，也不修改原始输入文件。

---

## 解决的问题与输入输出界定

传统自动矢量化工具（如像素轮廓追踪或均匀超像素三角剖分）处理动漫角色时面临两类常见问题：其一是将黑色描边、排扣、衣服褶皱与五官细节原样追踪成细碎弯曲路径，画面缺乏平面构成感；其二是生成的 SVG 仅为扁平排列的碎片，下游在 Illustrator、Figma 或网页端难以按身体部件调整。

本系统将多源判别式视觉解析与共享边平面覆盖几何结合，针对**主体与背景分离清晰的单角色图像（含透明通道的 PNG/WebP，或纯色/简明背景的立绘插画）**，输出以下结构化产物：

- **真分层彩色 SVG (`*.svg`)**：内部仅含纯色直边多边形（`M...L...Z`），相邻色面共享精确几何顶点，并按绘制先后归入 8 个语义图层组（`<g id="layer-back-hair">`、`lower-garment`、`legwear-footwear`、`torso-upper`、`limbs-skin`、`face`、`front-hair`、`accessories`），可直接按层显隐、选区或换色。
- **同构中性结构底稿 (`*-neutral.svg`)**：与彩色成稿逐顶点共享同一几何网格，用建筑灰阶展示部件主辅切面关系，便于脱离色彩干扰检验造型。
- **超采样抗锯齿预览图 (`*.png`)** 与结构统计清单 (`*-manifest.json`)。

系统内置三档构成预设，覆盖不同使用场景：
- `standard`（标准层构）：约 35–55 个色面，均衡保留发型、服饰主辅折面与标志性配饰（发结、眼镜、领巾、手持物等）。
- `detailed`（精细折面）：约 60–85 个色面，保留更丰富的裙褶、发束明暗与局部装饰层次。
- `puzzle`（印象谜题）：约 16–28 个大尺度几何块面，省略次级衣褶，仅保留角色剪影、代表色比例与核心识别特征，适合角色竞猜与极简海报。

---

## 快速启动

### 1. 启动本地交互式工作台（推荐）

Windows 环境可直接双击根目录下的 `run.bat`，或在终端执行：

```powershell
.\.venv\Scripts\python.exe -m lcvg serve --port 7870
```

启动后浏览器自动打开 `http://127.0.0.1:7870/`。首页提供四组内置实测角色样张，可直接体验三档构成秒级切换、原图/中性稿对照、语义 `<g>` 图层显隐开关、点击画面多边形定位换色，以及分层 SVG / PNG 导出。

### 2. 命令行单图与批量处理

检查本机模型、GPU/CPU 推理设备与存储空间状态：

```powershell
.\.venv\Scripts\python.exe -m lcvg check
```

转换单张角色图（支持 `--preset standard|detailed|puzzle`、`--transparent` 透明底等选项）：

```powershell
.\.venv\Scripts\python.exe -m lcvg render assets\examples\dev\input-example2.jpg -o output\demo --preset standard
```

只读批量转换多张角色并自动拼合横向对照总览图（`comparison_montage.jpg`）：

```powershell
.\.venv\Scripts\python.exe -m lcvg batch assets\examples\dev\input-example2.jpg assets\examples\dev\input-example4.jpg -o output\batch_demo --presets standard detailed puzzle
```

---

## 核心处理流程

1. **前景提取与线稿消融 (`lcvg/preprocess.py`)**：优先读取原图 Alpha 通道；无透明通道时调用本地 `AnimeSeg` 提取角色主体并剔除远离身体的孤立地面杂物，同时剔除平底背景在弯曲手臂/腰侧围出的封闭负空间。随后通过形态学闭合差检测细暗描边（保留深色头发与深色衣料本体），由内部净色修补线稿并执行频域 L0 梯度平滑。
2. **双尺度部件语义与空白脸构造 (`lcvg/semantics.py`)**：在保留原始线条与五官特征的源图上运行 18 类服饰解析（`SegFormer-B2`）、133 点全身姿态（`DWPose`）及头部自适应裁剪框内的 7 类动漫解析（`Anime-Face-Segmentation`）。五官与面部核心闭合为单一无五官静面，前发刘海与跨鼻梁的眼镜框保持锐利切入；颈部在颌线收窄处分离为独立阴影面。高对比配饰经反周期纹理过滤后保留，避免衬衫排扣等重复表面纹样碎片化；可用 GPU 时由 `SAM 2.1` 对部件边缘做局部贴合。
3. **闭合线稿盆地与主辅平面切分 (`lcvg/facets.py`)**：在服饰与鞋袜层内提取具备足够厚度的闭合线稿盆地（使白袜与后方白衬裙、蓬袖与衣身保持独立），滤除狭窄蕾丝花边；大面积衣身、裙摆与发块按明暗分布或姿态轴线切分为 1–3 个方向明确的平面。
4. **共享边直边多边形化 (`lcvg/geometry.py`)**：从二维区域标签提取单位网格共享有向边，构造包含画布背景的拓扑覆盖（`PlanarCoverage`），通过 `GEOS coverage_simplify` 同步简化外轮廓与内部共边，配合短边楔形折叠与近共线度二顶点消除，生成无裂缝、无重叠的长直边多边形。
5. **角色色板与邻接对比度求解 (`lcvg/palette.py`、`lcvg/svg_export.py`)**：从无描边腐蚀核心采样 CIELAB 色值，统一肌肤冷暖，并为跨部件相邻近色块（如白手套贴白袖、白袜贴浅色裙面）施加受控明度或淡彩阶差，最终按八层绘制顺序序列化为标准 `<g>` 分层 SVG。

---

## 本机数据存储与目录说明

运行时产生的所有中间数据与成品均保存在当前项目目录内：

- `models/`：本地离线权重（`AnimeSeg`、`SegFormer-B2`、`Anime-Face-Segmentation`、`DWPose`、`SAM 2.1`，合计约 583 MB）。
- `work/`：按输入图像 SHA-256 组织的感知缓存（`work/<sha256>/`）。首次解析单张图像在 RTX 4080 SUPER 上约需 2–5 秒；同一角色后续切换构成档位、调整色面预算或折线力度时直接复用感知缓存，几何重算约需 0.3–0.8 秒。
- `output/`：命令行渲染结果、批量对照图及工作台保存的 SVG / PNG 成品。
- `docs/ARCHITECTURE_DECISION.md`：从前序原型 `stylish-design/` 审计、取舍到本仓库重构的完整工程决策说明。

运行自动化测试套件：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
