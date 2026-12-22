# colab-use：用 Colab 跑 MiniMax-H3 生图与生视频

全程在终端里完成，不用打开 notebook。底层用的是谷歌官方的 [Colab CLI](https://github.com/googlecolab/google-colab-cli)（`colab` 命令，2026 年 6 月发布），本仓库的 `./h3` 在它外面包了一层，负责开机、装环境、生成（MiniMax-H3-Image 文生图/改图，以及 MiniMax-H3 文生视频/图生视频含立体声音频）、下载和关机。

```bash
uv tool install google-colab-cli      # 一次性：安装官方 Colab CLI
colab usage                           # 一次性：浏览器授权 Google 账号，顺便看 CU 余额

./h3 up                               # 开 A100 80GB（没空就排队，最多等 90 分钟）→ 装 ComfyUI → 下载 ~49GB 生图权重 → 启动（拿到 GPU 后约 10 分钟）
./h3 up --models both                 # 同时下载生图 + 视频权重（~76GB，共用文本编码器）；只做视频用 --models video（~54GB）
./h3 gen "A detailed English prompt ..." -n 2         # 文生图，PNG 下载到 ./outputs/
./h3 gen -f prompts.txt --mp 4                        # 批量，用 4MP 先试提示词
./h3 edit "Keep <Picture 1> ..., but ..." photo.png   # 改图 / 多图参考
./h3 video "integrated_multimodal_description: ..."   # 文生视频（MP4，24fps + 立体声），加 --image / --last 为图生视频
./h3 down                             # 关机，停止扣 CU（用完一定要执行）
./h3 drive on                         # 可选，一次性：之后出的图/视频自动再存一份到谷歌云盘
```

## 结论

- **生图用 `MiniMax-H3-Image`**（2026-11-10 开源），**视频+音频用 `MiniMax-H3`**（FL2VA 模型，支持文生视频和首帧/首尾帧图生视频）。两者共用同一个 Qwen3-VL-32B int8 文本编码器，通过 `./h3 up --models image|video|both` 按需下载。
- **推荐的组合是 ComfyUI ≥ 0.45 加 Comfy-Org 重新打包的 int8-ConvRot 权重**（[MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) ~49 GB，[MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) ~54 GB，两套合并 ~76 GB）。官方原版仓库单套约 135～144 GB，在 Colab 上每次开机都得重新下载，不划算。
- **GPU 首选 A100 80GB**（实测约 8.9 CU/小时）。Pro+ 用户用 G4（RTX PRO 6000 96GB）更快。L4 和 T4 不推荐。
- **省 CU 的办法**：Colab 按 VM 开着的时长计费，不管 GPU 有没有在算。所以要攒一批提示词一次跑完，再立刻 `./h3 down`。批量任务可以加 `--down`，跑完自动关机。
- ⚠️ **两者的许可证都不覆盖美国、欧盟、英国和韩国**，而 Colab 的 VM 不能选地区，经常分配在美国。详见下文「许可证」一节。

## H3 和 H3-Image

| | MiniMax-H3（`./h3 video`） | MiniMax-H3-Image（`./h3 gen` / `edit`） |
|---|---|---|
| 输出 | 4–15 秒视频，24 fps + 32 kHz 立体声音频，原生短边 768（上限 1344×768） | 静态图，原生约 16MP（4096²），文生图与编辑共用一个 checkpoint |
| DiT | 33B（本工具用 FL2VA 变体，支持 T2V / 首尾帧 I2V） | 33.1B，去掉了音频层 |
| 文本编码器 | Qwen3-VL-32B int8（取第 50 层 hidden states，与 H3-Image 共用一份） | 同一个 |
| 采样 | 默认 20 步（res_multistep/simple，蒸馏掉了 CFG）；`--turbo` 配合 LightX2V v1.1 LoRA 降到 8 步 | 6 步，蒸馏掉了 CFG（不支持 negative prompt，也不能改步数） |
| 条件输入 | 可选首帧（`--image`）与尾帧（`--last`） | 最多 16 张参考图，提示词里用 `<Picture 1>`、`<Picture 2>`… 指代 |

## 方案对比

| 方案 | 每次开机下载量 | 单卡显存 | 在 Colab 上的问题 |
|---|---|---|---|
| **ComfyUI + Comfy-Org int8（本仓库采用）** | **~49 GB** | 80 GB 卡上能全部常驻 | 无明显问题；还附带网页界面和官方模板 |
| ComfyUI + Comfy-Org bf16 DiT | ~68 GB | 需要 ≥70 GB | 与原版数值一致，但下载更大，速度未必更快 |
| 官方 diffusers（`ModularPipeline`） | ~135 GB | 峰值约 65 GB，需要 auto CPU offload | 下载和加载都慢，系统内存也吃紧 |
| vLLM-Omni / SGLang | ~135 GB | 单卡需要 DLO 逐层 offload | 主要面向多卡服务器；要装 vLLM 0.33 + cu130，装起来麻烦 |
| DiffSynth-Studio 低显存 | — | 24 GB（4090）也能跑 | 针对小显存卡；Colab 上没必要用 |

Comfy-Org 打包的权重为什么这么小：

- **pruned**：H3 的 DiT 里约 13B 参数在 AdaLN 分支上，而 6 步采样的时间步是固定的，这部分可以提前算好再删掉。DiT 因此从 66 GB 降到 40 GB（bf16），不损失精度。
- **int8-ConvRot**：一种基于旋转的 int8 量化，再把 DiT 压到 21 GB。DiffSynth 的文档称它“几乎无损”。
- **文本编码器**：截断到模型实际用到的第 50 层，bf16 是 51.5 GB，int8 是 27 GB。

## GPU 选择与花费（粗估）

| 运行时 | 显存 | 约 CU/小时 | 说明 |
|---|---|---|---|
| A100 80GB（High-RAM） | 80 GB | ~8.9（2026-11 实测） | **首选**。int8 权重（约 46 GiB）可以全部留在显存里 |
| G4 RTX PRO 6000 | 96 GB | ~9 | 仅 Pro+，我们的账号没有权限（申请返回 400）。Blackwell 架构，比 A100 快；bf16 DiT 也放得下 |
| H100 | 80 GB | 5～18（社区实测差异大） | 仅 Pro+，我们的账号没有权限（申请返回 400）。最快，先在资源面板确认费率 |
| A100 40GB | 40 GB | ~5.3 | 能跑，但文本编码器要在显存和内存之间来回换，较慢 |
| L4 / T4 | 24 / 16 GB | — | 不推荐（T4 不支持 bf16） |

CU 费率除标注实测的以外都来自社区测量。Google 不公布费率，以 Colab 资源面板或 `./h3 status` 显示的为准。

**每张图的耗时**（2026-11 在 A100 80GB 上实测）：4MP 文生图 30.5 秒，这已经包含第一张图把权重读进显存的时间；4MP 编辑（1 张参考图）19.4 秒。16MP 还没有实测，像素是 4MP 的 4 倍，耗时至少也是 4 倍，以 `./h3 gen` 打印的实际耗时为准。H100 和 G4 更快。

**固定开销**：实测 `./h3 up` 用时 11.1 分钟，其中下载权重 10 分钟，在 A100 上约 1.6 CU。那次下载没有用上 hf_xet；现在下载放在单独的子进程里，CPU VM 上实测单个文件约 0.15 GB/s，A100 上应该能快一些。所以 Colab 适合攒一批提示词一次跑完。按 Pro 的价格（$9.99/100 CU）算，A100 上一张 16MP 图估计约 0.2 CU，约 $0.02（按每张约 90 秒估算，还没有实测）。作为对比，MiniMax 官方 API 的 4K 图价格约 $0.069 一张。

**为什么不把权重存在谷歌云盘**：2026-11-23 在 2 核 CPU VM 上实测同样 49 GB：从 Hugging Face 下载 0.104 GB/s（7.9 分钟）；从云盘挂载目录读回只有 0.054 GB/s（约 15 分钟），8 路并行读也一样。网上说的“第二次读快 1000 倍”是同一台 VM 上的本地缓存，而 `h3` 每次都是新 VM。另外每台新 VM 挂载云盘都要在浏览器里点一次同意。所以云盘只用来备份出图（见下文），不用来缓存权重。

**一次至少生成几张才划算**：把开机的固定开销平摊到每张 16MP 图上：

| 一次开机生成 | 1 张 | 3 张 | 5 张 | 10 张 | 20 张 | 50 张 |
|---|---|---|---|---|---|---|
| 每张均摊成本 | $0.19 | $0.08 | $0.055 | $0.038 | $0.030 | $0.025 |

一次至少出 **4～5 张**定稿，才比官方 API 便宜。不到 4 张又不急的话，先记在 `prompts.txt` 里攒着，攒够一批再开机。比较划算的做法是在一次开机里做完一整轮：先用 `--mp 4` 每条出几张试稿，挑好后再出 16MP 定稿，然后立刻关机（或者加 `--down` 自动关机）。例外情况：Colab 的计算单元购买 90 天后过期，手上的 CU 快过期时，就不用太在意这个门槛。

## 用法

### 准备（只做一次）

1. 安装官方 Colab CLI：`uv tool install google-colab-cli`（或 `pip install google-colab-cli`）。它只支持 macOS 和 Linux。
2. 运行任意 `colab` 命令（比如 `colab usage`），按提示在浏览器里授权 Google 账号。消耗的是这个账号的 Colab 计算单元（CU）。
3. 如果要用 `./h3 ui` 或 `./h3 shell`，需要 `~/.ssh/id_ed25519`（Colab 不接受 RSA 密钥）。没有的话运行 `ssh-keygen -t ed25519` 生成。
4. （可选）把 `h3` 链接进 PATH，之后在任何目录都能直接运行 `h3`：`ln -s "$PWD/h3" ~/.local/bin/h3`。

### 命令

| 命令 | 作用 |
|---|---|
| `./h3 up [--models image\|video\|both] [--gpu A100,G4] [--wait 90m] [--dit int8\|bf16] [--enhancer]` | 开机、装 ComfyUI、下载权重、启动服务。`--models` 默认 `image`（~49 GB），`video`（~54 GB），`both`（~76 GB）；在同一台 VM 上先后装不同套装会自动合并保留。开机时按 `--gpu` 的顺序申请（默认 `A100,G4`，都加 `--high-mem`），都没空就一直排队，最多等 `--wait`（默认 90 分钟，`0` 表示只试一轮）。排队时网络中断会先确认没有多开 VM，再接着排。同一个会话名同时只能有一个 `up`，后来的会直接退出（退出码 75）。账号没权限的 GPU 会自动跳过：我们的账号没有 G4 和 H100 的权限，实际只排 A100 |
| `./h3 gen "prompt" [-n 2] [--aspect 16:9] [--mp 16] [--seed 42] [--enhance] [--down]` | 文生图。`-f prompts.txt` 为批量模式，每行一条，`#` 开头的行忽略 |
| `./h3 edit "prompt" a.png [b.png ...]` | 图像编辑或多图参考（最多 16 张），提示词里用 `<Picture 1>`、`<Picture 2>`… 指代 |
| `./h3 video "prompt" [--image FIRST] [--last LAST] [--seconds 5] [--aspect 16:9] [--res 768] [--steps N] [--turbo] [-n 1] [--down]` | 文生视频 / 首尾帧图生视频（MP4，24 fps + 32 kHz 立体声）。`-f prompts.txt` 批量模式。需先 `up --models video` 或 `both` |
| `./h3 ui` | 通过 SSH 端口转发，在本机浏览器打开 `http://127.0.0.1:8188` 使用 ComfyUI 网页界面，只有你自己能访问 |
| `./h3 status` | 会话信息、GPU 显存和利用率、ComfyUI 队列、CU 余额和费率 |
| `./h3 logs [-n 200]` | ComfyUI 日志末尾（排查 OOM 或报错用） |
| `./h3 restart` | 重启 ComfyUI，清空显存和队列 |
| `./h3 shell` | SSH 登录到 VM |
| `./h3 down` | 关机，停止计费 |
| `./h3 drive on [--folder 名字] \| off \| status` | 云盘备份开关，见下文 |

- **输出**：生图存成 `outputs/t2i_<时间>_<序号>_s<seed>.png`（编辑为 `edit_...png`），视频存成 `outputs/t2v_<时间>_<序号>_s<seed>.mp4`（图生视频为 `i2v_...mp4`），旁边都有同名 `.json`，记录提示词、seed、尺寸、帧数和耗时。开了云盘备份时，云盘里也有同名的一份。
- **多个会话**：`./h3 -s 名字 up` 或者设环境变量 `H3_SESSION`。
- **画幅和分辨率**：生图 `--aspect` 可选 1:1、4:3、3:4、3:2、2:3、16:9、9:16、21:9，`--mp 16` 对应官方推荐尺寸（如 4096×4096），有效范围约 4～20MP，4MP 大约快 4 倍。视频原生短边 768，面积上限 1344×768（16:9），图生视频不传 `--aspect` 时自动按首帧（或尾帧）比例计算画布。

### 生成视频

先带 `--models video`（只做视频，~54 GB）或 `--models both`（图+视频，~76 GB）开机，再用 `./h3 video` 生成：

```bash
./h3 up --models video

# 文生视频（T2V，默认 5 秒、16:9 1344×768、20 步）
./h3 video "integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: ..."

# 首帧图生视频（I2V，不指定 --aspect 时按首帧图片比例算画布）
./h3 video "integrated_multimodal_description: [Shot 1] ..." --image first.png --seconds 8

# 首尾帧生视频
./h3 video "integrated_multimodal_description: [Shot 1] ..." --image first.png --last last.png --seconds 6

# 用 LightX2V 8 步 LoRA 快速试提示词，定稿时去掉 --turbo 跑 20 步
./h3 video "integrated_multimodal_description: [Shot 1] ..." --turbo --res 480
```

- **提示词**：官方推荐**结构化英文长描述**（包含分镜画面、镜头运动、环境音与配乐），例如 `integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: ...`，详见[官方视频提示词指南](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)。模型不支持 negative prompt。
- **时长与帧数**：`--seconds` 接受 4～15 秒，模型要求帧数为 `17k + 5`（24 fps），例如 4 s→107 帧、5 s→124 帧、10 s→243 帧、15 s→362 帧；音频为 32 kHz 立体声。
- **为什么选这套权重**：
  - 视频 DiT（`minimax_h3_fl2va_pruned_int8_convrot`，20.97 GB）、视频 VAE（int8，2.81 GB）和音频 VAE（fp32，0.61 GB）采用 [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) 打包的 pruned `int8_convrot` 版本，也是官方 ComfyUI 模板默认用的版本；官方原版仓库单分支约 144 GB，在 Colab 上每次开机重新下载太不划算。
  - 文本编码器沿用生图的 `qwen3vl_32b_minimax_h3_int8_convrot`（27.14 GB，与 `Comfy-Org/MiniMax-H3` 里同名文件 sha256 一致），`--models both` 时只下载一份。
  - 默认 20 步；`--turbo` 加载 [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) 的 8 步 v1.1（768p）LoRA（1.96 GB）。没用更新的 v1.2：它多带了 AdaLN 分支的权重，是按未剪枝的原版做的，套在 pruned DiT 上时 ComfyUI 会报 `adaln_proj` 形状不匹配，只能套上一部分（2026-11-27 在 A100 上实测）。文档说明加速后动作幅度和音频表现会略软，适合快速试提示词和构图，定稿建议去掉 `--turbo` 跑 20 步。
- **耗时、显存与 CU**（2026-11-27 在新加坡的 A100 80GB 上实测，费率 10.99 CU/小时）：
  - `up --models both`：GPU 排队 9.9 分钟（排队不扣 CU），之后安装只用 4.5 分钟，其中 76 GB 权重用 hf_xet 下载 3.3 分钟（约 0.38 GB/s）。
  - 5 秒 1344×768 文生视频，20 步：312.8 秒（含第一次把视频模型读进显存），约 0.95 CU。
  - 同样参数的图生视频，20 步：342.5 秒，约 1.05 CU。
  - `--turbo` 8 步：约 134 秒（含第一次套 LoRA），约 0.4 CU。
  - 下载一条 5 秒 mp4（约 3.5 MB）只要几秒。生成完成后 `nvidia-smi` 显示占用约 48～50 GB（不是峰值），80 GB 的卡够用。
  - `remote/generate.py` 在生成期间每 30 秒打印一行进度，避免本地误判连接断开。
- **超过 1 MB 的图片会自动分块上传**：`colab upload` 把整个文件放进一个请求，2026-11-27 实测 1 MB 用 2.3 秒，3 MB 要 219 秒，8 MB 的 PNG 两次都在 5 分钟后报 408 超时。现在 `h3 video`（首帧/尾帧）和 `h3 edit`（参考图）遇到大于 1 MB 的文件会自动按 1 MB 分块上传，再到 VM 上拼接并校验 sha256。2026-11-27 在 CPU 运行时上实测：8.2 MB 的 PNG 150 秒、30 MB 文件 294 秒，两次 sha256 都一致，碎片已清理。能传上去了，但还是慢（约 0.05～0.1 MB/s）。对于几十 MB 的原图，如果只想省上传时间，可以先缩小再传（模型反正会把视频首帧缩放到画布大小），例如 `ffmpeg -i in.png -vf scale=1344:768 -q:v 2 first.jpg`。

### 提示词（生图）

模型最适合**详细的英文描述**：主体、构图、光线、材质，以及画面里要出现的文字（用引号括起来）。它不支持 negative prompt，不想要的东西直接写进正向提示词。

习惯写中文短句的话，用 `./h3 up --enhancer` 额外下载 7.3 GB 的 Qwen3.5-9B，之后 `./h3 gen "一只在雪地里的橘猫" --enhance --aspect auto` 会先把中文短句扩写成英文长描述，并由它推荐画幅。

### 出图备份到谷歌云盘

```bash
brew install rclone       # 一次性（Linux 见 https://rclone.org/install/）
./h3 drive on             # 一次性：浏览器里授权 rclone，选要备份到的 Google 账号
```

打开后，每次 `gen` / `edit` / `video` 出的文件除了下载到本地，还会从 VM 直接传一份到「我的云端硬盘/h3-outputs」，旁边有同名 `.json`。之后不用再授权，agent 调用也会自动备份。`--folder` 可以换文件夹，`./h3 drive off` 关闭，设置存在 `~/.config/h3/drive.json`。

- **怎么做到的**：rclone 只申请 `drive.file` 权限，只能看到它自己创建的文件，碰不到云盘里的其他东西。每次生成前，`h3` 把本机 rclone 配置里 `h3drive` 这一段（含授权令牌）用 `colab upload` 传到 VM 的 `/content/h3_rclone.conf`，VM 第一次用时会从 rclone.org 下载 rclone（约 30 MB）。令牌只放在你自己的 VM 上，VM 关机后就没了。
- **备份失败不影响出图**：图照样下载到本地，命令行会提示失败原因，`--json` 里是 `backup_error`，退出码不变。
- **为什么不挂载云盘**：Colab 的 `drive.mount` 在每台新 VM 上都要在浏览器里点一次同意，还要回终端按回车，agent 调用时没法用。

### 给 agent / 脚本调用

任何 agent（Claude、Codex、Cursor 等）和脚本都可以调用，前提是能执行命令行并能访问 Google。完整规则和 JSON 格式写在 `h3 --help` 里，会随工具一起更新。推荐用下面的一次性写法，无论成功失败最后都会关机。只有 `up` 的退出码是 75 时不关：那说明已经有别的进程在用同一个会话名排队或安装，VM 是它的：

```bash
h3 up || { s=$?; [ $s = 75 ] || h3 down; exit $s; }; h3 gen "detailed English prompt" --mp 4 -o DIR --json; s=$?; h3 down; exit $s
h3 up --models video || { s=$?; [ $s = 75 ] || h3 down; exit $s; }; h3 video "integrated_multimodal_description: ..." -o DIR --json; s=$?; h3 down; exit $s
```

加 `--json` 后，stdout 只输出 JSON Lines：生图每张一行 `{"event": "image", "ok": true, "path": "...", ...}`，视频每条一行 `{"event": "video", "ok": true, "path": "...", "frames": 124, "fps": 24, ...}`（开了云盘备份时还有 `"backup": "h3-outputs/..."`），最后一行是 `{"event": "done", ...}`。如果还没开始生成就失败了（例如没有会话或参数错误），输出的是 `{"event": "error", ...}`。退出码非 0 表示至少有一张/一条失败，下载失败也算。

在各个 agent 的说明文件（AGENTS.md、CLAUDE.md、`.cursorrules` 等）里加上这一段就够了：

> 需要生成或修改图片、或生成视频时，用 `h3` 命令（MiniMax-H3-Image / MiniMax-H3，跑在 Colab GPU 上，按开机时长计费）。调用前先运行 `h3 --help`，读其中「给 agent / 脚本调用」一节，并严格按里面的规则使用；用完必须执行 `h3 down`。

### 原理

`./h3` 只在本机调用 `colab` 命令：

- `colab new` 开机。
- `colab exec` 把 `remote/setup.py` 和 `remote/generate.py` 发到 VM 的内核里执行。
- `colab upload` / `colab download` 传参考图和结果。
- `colab ssh --proxy-mode` 用来做端口转发。

ComfyUI 作为后台进程跑在 VM 上，`remote/h3_comfy.py` 通过 `127.0.0.1:8188` 的 API 提交工作流。生图参数和官方模板一致（euler / simple / 6 步 / cfg 1）；视频参数和官方 `video_minimax_h3_i2v` 模板一致（res_multistep / simple / 默认 20 步，`--turbo` 8 步 / BasicGuider / 24 fps + 立体声音频 MP4）。

### 常见问题

| 现象 | 原因和解决办法 |
|---|---|
| 授权时报 `Scope has changed from ... to ...` | 授权页上没有勾选全部权限。重新运行 `colab usage`，在授权页勾选“全选”再继续 |
| 授权成功了，但下一条命令又要重新登录；之前出现过 `Could not save the OAuth token to the OS keyring` | macOS 钥匙串不可写（常见于 SSH 登录的终端）。先运行 `security unlock-keychain ~/Library/Keychains/login.keychain-db`，再重新授权 |
| `./h3 up` 报「已经有人在排」（退出码 75） | 另一个终端或 agent 正在用同一个会话名运行 `h3 up`，提示里有它的进程号和开始时间。等它用完再来，这时不要 `./h3 down`，会关掉它的 VM。确实要同时开两台就换会话名：`./h3 -s 名字 up`，两台分别计费。那个进程退出或被杀后锁会自动释放，不用手动清理 |
| `./h3 up` 报「没有拿到 A100」 | 申请 GPU 一直返回 `Service Unavailable`（503）。付费也不保证能拿到卡，2026 年 6 月起 A100、H100、G4 经常紧张，官方说是算力不够（[colabtools#6014](https://github.com/googlecolab/colabtools/issues/6014)）。等待期间没有开机，不扣 CU。2026-11-17 到 12-22 申请了 293 次 A100，只成功 7 次，其中 3 次连续排了 46～61 分钟才拿到，所以默认等 90 分钟。可以过一会儿再试，或者加大 `--wait`（如 `--wait 3h`）。我们的账号没有 G4 和 H100 的权限，加上也没用 |
| `./h3 up` 报「Colab 登录失效了」 | 登录令牌约 1 小时过期，排队时会自动刷新，刷新时断网会接着排。报这一条说明授权真的失效了，或者读不到钥匙串。在终端运行 `colab usage` 重新登录，用 `colab sessions` 确认没有 `[?]` 开头的 VM，再运行 `./h3 up` |
| `./h3 up` 说账号下多了一台「没有本地记录的 VM」 | 申请 GPU 的请求超时或断线了，但服务器还是分配了 VM。这台 VM 在计费，`h3 down` 和 `colab stop` 都关不掉。打开 Colab 网页，在「运行时 → 管理会话」里终止它，再重新 `./h3 up` |
| 输出里出现 `RuntimeError: Connection was lost.`，之后很久没有动静 | `colab exec` 和 VM 内核的连接断了，它不会自己退出，VM 却一直在计费。h3 会盯着：colab 报告断开后 60 秒内没有新输出，或者 15 分钟完全没有输出，就停止等待。`up` 会在同一台 VM 上重新运行安装（最多 3 次，已完成的步骤跳过）；`gen` / `edit` / `video` 直接报错退出，不会自动重试，以免重复生成，VM 仍开着，可以重跑命令或者 `./h3 down` |
| 下载权重很慢 | 看 `up` 日志里的 `hf_xet：` 一行：显示“未启用”说明退回了普通 HTTP |
| 在 Claude Code 等沙箱里运行 `colab` 时卡在授权或请求超时 | 沙箱拦截了 `oauth2.googleapis.com` 等域名。在沙箱外运行 |
| 云盘备份报错，提到 `client_id`、`invalid_client` 或 `unauthorized` | rclone 自带的共享 Google 凭据正在下线（rclone 1.76 提示“2026 年内停止工作”）。按 [rclone 文档](https://rclone.org/drive/#making-your-own-client-id) 建一个自己的 client ID，然后运行 `rclone config update h3drive client_id=<ID> client_secret=<SECRET>` 和 `rclone config reconnect h3drive:` |
| 云盘备份报错 `token expired` / `invalid_grant` | 授权被撤销或过期了。运行 `rclone config reconnect h3drive:` 重新授权 |

## 许可证

**MiniMax-H3-Image**（生图，[原文](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE)）要点：

- 授权地域为全球，**但排除欧盟、英国、韩国和美国**；在排除地域使用模型或其输出不在授权范围内。排除地域的用户可以联系 MiniMax 单独申请授权。
- 年收入超过 100 万美元，或者对第三方提供托管服务（API、网页等），需要事先申请书面授权。

**MiniMax-H3**（视频，[原文](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)）要点：

- 授权地域同样**排除欧盟、英国、韩国和美国**（与 H3-Image 相同）。
- 商用产品年收入超过 **2000 万美元**需事先申请书面授权。
- 商用产品界面需要显著标明 **"MiniMax H3"**。
- 另注意：ComfyUI 文档里写着「本地生成内容商用要通过 Comfy 获取授权」，这与 MiniMax 许可证原文不一致，商用前请先自行确认。

Colab 不能选择机房。实测分配到过美国（us-east4）和新加坡，同一账号每次可能不同。`./h3 up` 会通过 ipinfo.io 显示 VM 所在地（用 `--no-location-check` 关掉）。运行前请自己确认用法是否合规。

## 文件说明

- `h3`：本机命令行入口，Python 3 标准库，不需要装任何依赖。
- `remote/setup.py`：在 VM 上执行的初始化脚本，负责检查硬件和所在地、安装 ComfyUI、按 `--models` 并行下载生图/视频权重（放在单独的子进程里执行，确保用上 hf_xet）、启动服务，最后合并写出 `/content/h3_config.json`。
- `remote/generate.py`：在 VM 上执行的生成任务（生图/改图/视频），执行期间定期打印心跳防止连接误判超时；每完成一条输出一行 `H3_RESULT`，本机据此下载；开了云盘备份时先把结果传到云盘。
- `remote/h3_comfy.py`：只用标准库的 ComfyUI API 客户端，负责拼生图与视频工作流、提交任务、轮询结果、上传参考图、解析与合并配置；`DriveBackup` 负责用 rclone 备份到云盘。
- `tools/validate_graphs.py`：用本地（CPU）ComfyUI 的校验逻辑检查全部生图与视频工作流，确认节点名、参数名和取值都合法，不需要 GPU，也不需要真实权重。
- `tests/`：标准库 `unittest` 测试套件（不联网、不连 Colab），覆盖帧数/画布计算、视频工作流图、LoRA 落盘路径、配置兼容与合并，用假 `colab` 跑的 CLI 端到端回归测试，以及 GPU 排队逻辑（`test_h3_queue.py`，用假时钟，不用真的等）。

## 参考

- 模型卡：[MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)、[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- 视频提示词指南：[VIDEO_PROMPT_WRITING_GUIDE_base_en.md](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
- ComfyUI 打包权重：[Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)、[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)、[lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo)；ComfyUI 教程：[docs.comfy.org](https://docs.comfy.org/tutorials/image/minimax/minimax-h3-image)
- diffusers 文档：[MiniMax-H3-Image pipeline](https://huggingface.co/docs/diffusers/main/en/api/pipelines/minimax_h3_image)
- vLLM-Omni 部署配方（含 H200 实测延迟）：[recipes.vllm.ai](https://recipes.vllm.ai/MiniMaxAI/MiniMax-H3-Image)
- DiffSynth-Studio 低显存方案：[文档](https://diffsynth-studio-doc.readthedocs.io/en/latest/Model_Details/MiniMax-H3-Image.html)
- 官方 Colab CLI：[googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli)
- Colab GPU 与 CU 费率（社区整理）：[fastero.com](https://fastero.com/blog/google-colab-gpu)
