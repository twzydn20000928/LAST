# 用一条视频试用 LAST

如果只想看论文设置下的效果，可以直接打开[三个样本的七条件比较](../results/quickstart-three-videos.md)。如果想亲自验证，仓库附带一条 65 帧、512 × 512 的水印视频。下面从这条视频开始，全程在仓库根目录运行 Linux Bash 命令。

## 先用 CPU 复算已有结果

如果只想核对论文数据，从仓库根目录执行以下命令即可。只用 Python 标准库，无需下载模型或安装 PyTorch。

```bash
PYTHONPATH=src python3 -S tools/matched_primary_methods.py --family hunyuan --mode i2v \
  --methods last lfg --first 3 --reports results/hunyuan_i2v_primary24.json
```

它从逐视频记录汇总冻结清单的前三条视频，每条包含七种条件。以随机删帧（drop）为例，LAST 共读对 1,121/1,536 位，括号里的 0/3 表示三条视频均有消息位出错。这次计算只读取已有记录。要从真实 MP4 重新提取，可以继续下面的步骤。对同一条 65 帧原片，盲提取在共享 NVIDIA L40 上实测 86.4 秒，四线程 CPU 上实测 37.8 分钟，两端均读对 512/512 位。安装依赖和下载权重另计。[GPU 实测](../results/public_sailboat_minimal_cuda.json) · [CPU 实测](../results/public_sailboat_cpu_clean.json)

## 1. 读出公开视频里的文字

准备 Python 3.10 环境。只做提取和攻击时，安装读端依赖即可。

```bash
git clone https://github.com/twzydn20000928/LAST.git
cd LAST
python3.10 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH
export PYTHONNOUSERSITE=1
python -m pip install -r environments/reader-linux-py310-cu124.txt
python -m pip install --no-deps -e .
python -m pip check
```

选择一个新的工作目录。第一条 Python 命令准备公开示例的密钥和已知消息。第二条下载并核验视频编码器（VAE），约 986 MB。收到视频的人只需视频、对应密钥和编码器即可提取。

```bash
work="$HOME/last-sailboat-demo"
vae="$HOME/last-checkpoints/hunyuan_t2v"
video=examples/public_demo/sailboat.mp4
python examples/public_demo/prepare.py --output "$work"
python -m last.models --name hunyuan_t2v --directory "$vae" --vae-only --download --verify-manifest configs/checkpoint_files.json
python -m last.extract --family hunyuan --model-dir "$vae" --video "$video" --key "$work/secret.key" --output "$work/prediction.json"
python -m last.cli unpack-message --text --prediction "$work/prediction.json" --output "$work/recovered.txt"
cat "$work/recovered.txt"
```

原片预期文字为 `LAST public reader demonstration v1`。提取默认使用 CUDA。独占 GPU 时，可给 `last.extract` 或 `last.check_video` 加上 `--memory-fraction 1`，允许 PyTorch 按需使用最多整张卡的显存。默认上限为总显存的 20%。若使用 CPU，在 `last.extract` 或下文的 `last.check_video` 命令中加上 `--device cpu --progress`。在四线程 CPU 上，65 帧原片通过 62 个候选窗口恢复了全部 512 位，解出的 35 字节文本与原文一致，耗时约 38 分钟。35 帧删帧视频用时约 19 分钟。两项用时均来自共享服务器。[原片 CPU 实测](../results/public_sailboat_cpu_clean.json)

## 2. 在同一视频上比较两种删帧方式

以下命令分别随机删除 30 帧、连续删除 30 帧。两条输出都剩 35 帧。程序将受攻击的视频写入 MP4 后重新读取；已知消息只在提取结束后用于评分。

```bash
python -m last.check_video --video "$video" --video-id sailboat-demo-v1 --demo-codec-threads \
  --family hunyuan --model-dir "$vae" --key "$work/secret.key" --message "$work/message.bin" \
  --condition drop --condition clip --output "$work/two-deletions"
cat "$work/two-deletions/summary.md"
```

| 公开示例的 GPU 实测 | 正确位数 | 比特准确率 | 整条消息恢复 |
|---|---:|---:|---|
| 随机删除 | 471/512 | 91.99% | 否 |
| 插入 30 帧噪声 | 408/512 | 79.69% | 否 |
| 连续删除 | 512/512 | 100% | 是 |

随机删除后的同一份 35 帧 MP4，用四线程 CPU 提取读对 472/512 位，GPU 读对 471/512 位；两个设备的预测相差一位，均未恢复整串消息。[CPU 删帧实测](../results/public_sailboat_cpu_drop.json) · [GPU 删帧实测](../results/public_sailboat_minimal_cuda_drop.json)

上面的命令只执行两种删帧。要复测插帧一行，增加 `--condition insert` 并指定新的输出目录。移除全部 `--condition` 参数则运行原片和全部六项主表攻击。附录的组合攻击可用 `--condition drop30_crf28` 单独测试。[原始评分](../results/public_sailboat_attacks.json) · [附录八项攻击设置](STRESS.md)

如果还生成了同一条件下的 LFG-WM 适配版视频，可用同一个 `last.check_video` 命令，把 `--method` 设为 `lfg`，传入 **LFG 自己的成片和密钥**。两次运行保持视频编号、攻击种子和攻击条件相同，分别指定新的输出目录。默认读端是 LAST，补跑时会沿用原来的读端。

### 核对删掉了哪些帧

直接打开本次输出的 `summary.md`，点击攻击视频旁的 **edit record**。主表攻击记录中的 `removed_source_indices` 列出被删原帧，`received_to_source` 按播放顺序列出每个接收帧对应的原帧。编号从 0 开始，−1 表示新插入的噪声帧。附录攻击记录则给出各自的编辑参数，例如供帧视频的起始位置。

比较两种写入方法时，给同一原始样本的两个版本传相同的 `--video-id` 和 `--map-seed`。同一攻击的编辑位置由这两项共同决定。若把方法名也拼进视频编号，即使种子相同，两条视频也可能删掉不同的帧。

下面从该次运行的摘要重建原片帧号，无需重新提取。输出从 0 开始编号。例如保留序列以 `0, 2` 开头，表示收到的前两帧分别来自原片第 1 和第 3 帧。此映射供实验核对，盲提取时只读取受攻击的视频。

```bash
python - "$work/two-deletions/summary.json" <<'PY'
import json
import sys
from pathlib import Path
from last.temporal import attack_map

run = json.loads(Path(sys.argv[1]).read_text())
for condition in ("drop", "clip"):
    kept = attack_map(run["video_id"], condition, run["map_seed"])
    removed = sorted(set(range(65)).difference(kept))
    print(condition, "保留原帧号", kept, "移除原帧号", removed)
PY
```

要核对 LAST 实际选中的四帧窗口是否跨过原始时间组，可在盲提取完成后运行：

```bash
python tools/deletion_chain_audit.py --summary "$work/two-deletions/summary.json" --condition drop
python tools/deletion_chain_audit.py --summary "$work/two-deletions/summary.json" --condition clip
```

`intact_original_groups` 表示受到攻击后仍连续保留的原始四帧组数。使用 CCTA 路径时，`selected_windows` 是读端选中的窗口数，其中四帧完整且组编号也正确的数量记为 `intact_correct_windows`。例如在 `paper-003` 的随机删帧样本中，原有 16 组全部被打断，读端选了两个跨组窗口，整串消息未恢复。上述命令会核对受攻击 MP4 的文件摘要，可直接复用已有预测。 在公开帆船示例的 CPU 实测中，连续删除 30 帧后，原来的 16 组还有 8 组完整。读端选中的 3 组全部完整且编号正确，最终读对 512/512 位。新版报告还会核对实际编辑记录中的索引，索引与视频编号和种子确定的编辑不符时会报错。

如果评测被打断，再次运行上面的命令时，保留相同的视频、密钥和模型参数，把两个 `--condition` 参数替换为 `--retry-from "$work/two-deletions/summary.json"`，并将输出目录改为新的 `"$work/two-deletions-retry"`。程序会根据原记录只补跑失败或尚未完成的条件。原目录保存已有结果，新目录保存补跑结果。补跑的 `summary.json` 包含 `parent_summary_sha256`，可与 `sha256sum "$work/two-deletions/summary.json"` 的第一列核对，确认是哪一次运行留下的待补条件。

### 运行附录的八项攻击

要在同一条帆船视频上运行附录 Table 15 的全部八项攻击，先准备一条无水印视频供自然插帧使用。将下面的路径换成自己的文件，分辨率须为 512 × 512，至少 30 帧。 若手头是横屏或竖屏录像，可先按[供帧视频转换命令](STRESS.md#prepare-your-own-donor-clip)从中央裁出方形片段，再把生成的 `donor.mp4` 传给读端。

```bash
donor="/path/to/unmarked.mp4"
python -m last.check_video --video "$video" --video-id sailboat-demo-v1 --demo-codec-threads \
  --family hunyuan --model-dir "$vae" --key "$work/secret.key" --message "$work/message.bin" \
  --table15 --map-seed 0 --donor-reference "$donor" --output "$work/table15-map0"
cat "$work/table15-map0/summary.md"
```

这次运行给出一条视频在一种编辑映射下的八行结果。论文每种攻击使用五种映射。要复跑论文样本的自然插帧，请使用冻结清单指定的供帧视频。[供帧清单与复现命令](STRESS.md)

## 3. 在生成过程中写入自己的消息

沿用已激活的环境，安装生成依赖并下载完整的 Hunyuan 文生视频模型。此步需要可用的 NVIDIA GPU。若已有固定版本的完整模型，可将 `model` 指向该目录，并省略 `--download`。

```bash
python -m pip install -r environments/video-linux-py310-cu124.txt
python -m pip check
model="$HOME/last-checkpoints/hunyuan_t2v"
mine="$HOME/last-my-video"
python -m last.models --name hunyuan_t2v --directory "$model" --download --verify-manifest configs/checkpoint_files.json
python -m last.cli prepare-video --output "$mine" --prompt "A yellow kayak moves across a quiet lake" --seed 42 --text "我的第一段视频"
python -m last.smoke --family hunyuan --mode t2v --model-dir "$model" --case "$mine/case.json" \
  --key "$mine/secret.key" --message "$mine/message.bin" --output "$mine/run" --memory-gib 8 --offload sequential --marked-only --write-only
python -m last.extract --family hunyuan --model-dir "$model" --video "$mine/run/marked.mp4" \
  --key "$mine/secret.key" --output "$mine/prediction.json"
python -m last.score_message --message "$mine/message.bin" --prediction "$mine/prediction.json"
```

生成的成片位于 `$mine/run/marked.mp4`，新密钥位于 `$mine/secret.key`。文字最多占 64 个 UTF-8 字节。需要写入任意 512 位数据时，可将 `--text` 换为 `--message-file` 并提供恰好 64 字节的文件。[图生视频与 Wan-2.2 用法](../README.md#generate-and-evaluate-your-own-video)

要让接收方用同一把私钥读取第二条视频，可以给第二个样本指定第一条视频的密钥。下面准备一个新提示词、种子和消息，并把它们放在单独的目录中。

```bash
second="$HOME/last-second-video"
python -m last.cli prepare-video --output "$second" --key-file "$mine/secret.key" \
  --prompt "A red kayak passes a stone bridge" --seed 43 --text "我的第二段视频"
```

随后用前面的生成命令，把其中的 `$mine` 换成 `$second`。接收方提取时可继续使用第一条视频的密钥。核对第二条视频的比特准确率时，使用 `$second/message.bin`。

如果写入的是二进制文件，接收方可以从预测中取回完整的 64 个字节，包括末尾的零。发送方持有原文件时，再用 `cmp` 逐字节核对。两文件相同会返回状态码 0，有差异会返回 1。

```bash
python -m last.cli unpack-message --prediction "$mine/prediction.json" --output "$mine/recovered.bin"
cmp "$mine/message.bin" "$mine/recovered.bin"
```

例如，要检验自己生成的皮划艇视频在压缩、随机删帧后还能读回哪些位，接收方可以直接运行以下命令。两项攻击分别作用于同一原片，输出目录需为新目录。

```bash
python -m last.check_video --video "$mine/run/marked.mp4" --video-id kayak-42 \
  --family hunyuan --model-dir "$model" --key "$mine/secret.key" \
  --condition compression --condition drop --output "$mine/attacks"
cat "$mine/attacks/summary.md"
```

接收方可以在 `summary.md` 的 `BCH decoding` 列看到纠错结果。`failed` 表示译码器未能纠错，预测文件仍保留 512 位候选消息。`succeeded` 表示译码器找到了码字；要判断这 512 位是否与发送内容一致，仍需核对原消息。发送方拿到评测目录后，可以在 CPU 上与原消息核对。以下命令复用已保存的预测，输出每项攻击的正确位数、错误位置和整串恢复结果。

```bash
python -m last.score_message --summary "$mine/attacks/summary.json" \
  --message "$mine/message.bin" --show-errors
```

要查看纠错前后的差异，在独立提取命令 `last.extract` 中加上 `--include-pre-bch`，再用 `last.score_message --prediction` 和原消息评分。返回的 `raw_information_correct` 与 `correct_bits` 是纠错前、后分别读对的消息位数，分母均为 512。`changed_information_bits` 统计前后取值改变的消息位数。提取文件中的 `corrected_bits` 则覆盖整个 592 位码字，其中包含 80 个校验位。

在同一视频上测试多个攻击时，也可给 `last.check_video` 加上 `--include-pre-bch`。同时提供 `--message` 时，`summary.md` 会逐项列出纠错前后的正确位数和改变的消息位数。若接收方只有密钥，可先保存预测，再由发送方用原消息运行上述 `last.score_message --summary` 命令。

公开帆船示例可直接复验这一步。给第 2 节的攻击命令加上 `--include-pre-bch --device cpu` 并使用新输出目录。连续删去 30 帧后，独立读端在剩余的 35 帧上先读对 509/512 个消息位，纠错后为 512/512，原始文字完整恢复。四线程 CPU 这次用时约 18.5 分钟。[纠错前后实测记录](../results/public_sailboat_cpu_clip_pre_bch.json)

例如，Hunyuan 图生样本 `paper-000` 加噪后，纠错前读对 508/512 个消息位，纠错后读对 512/512 个。此时 `changed_information_bits` 为 4，而 `corrected_bits` 为 6，另外两处修改落在校验位上。同一样本随机删帧后，纠错前后均为 371/512，译码器报告失败，读端保留原始消息位预测。

若原消息是用 `--text` 写入的 UTF-8 文字，可在上述评分命令中加上 `--padded-text`，分别查看文字和末尾补零部分的正确位数。

例如，公开帆船视频的原消息占 35 字节，即 280 位文字和 232 位补零。重复 30 帧后，CPU 读对了 497/512 位，其中文字读对 272/280 位，补零读对 225/232 位，恢复的字节无法解码为 UTF-8。连续删除 30 帧时，这两部分全部恢复。要判断一条文本水印能否实际读出，可以同时查看 `exact_message` 和 `padded_text`。

### 把写入操作接到已有生成代码里

如果你已经能用 Hunyuan 或 Wan 生成视频，在最后一次去噪结束后取出潜变量 `endpoint`。论文配置下，它的形状是 `[1, 16, 17, 64, 64]`，分别对应批量、通道、潜时间、高和宽。下面两份文件可以沿用上一步生成的 32 字节密钥和 64 字节消息。在自己的生成程序里导入已安装的 LAST 包，在调用 VAE 解码之前写入：

```python
from pathlib import Path
from last.writer import mark_endpoint

inputs = Path.home() / "last-my-video"
marked = mark_endpoint(endpoint,
                       (inputs / "secret.key").read_bytes(),
                       (inputs / "message.bin").read_bytes())
```

随后用 `marked` 替换原程序送去缩放和解码的 `endpoint`。保留当前模型自己的缩放规则：Hunyuan 解码前除以 VAE 的 `scaling_factor`，Wan 使用逐通道的标准差和均值还原。两种调用都可在[生成代码](../src/last/smoke.py)中查看。成片导出后，用上面的 `last.extract` 读，再用 `last.score_message` 与原消息核对。

例如，Wan-2.2 的 16 个潜通道各有自己的均值和标准差。若你的生成器已给出归一化终点，且 VAE 与 `marked` 位于同一设备、按论文设置使用 float32 解码，可在解码位置使用下列代码。

```python
with torch.inference_mode():
    mean = marked.new_tensor(pipe.vae.config.latents_mean).view(1, 16, 1, 1, 1)
    std = marked.new_tensor(pipe.vae.config.latents_std).view(1, 16, 1, 1, 1)
    pixels = pipe.vae.decode(marked * std + mean, return_dict=False)[0]
    frames = pipe.video_processor.postprocess_video(pixels, output_type="pil")[0]
```

其中 `pipe` 是现有 Wan 生成管线，`torch` 为 PyTorch。若沿用管线原有的缩放与解码代码，只需把输入替换成 `marked`，确保同一组均值和标准差只用一次。

在 Hunyuan 图生样本 `paper-003` 上，将原消息的 512 位全部取反后重新写入同一终点，独立读端从导出的 MP4 中读对了新消息的 512/512 位。[端到端记录](../results/endpoint_writer_replacement_paper003.json)

用同一成片分别运行六项主攻击后，加噪和模糊各读对 512 位，压缩 502 位、随机删帧 238 位、插帧 482 位、连续删帧 500 位（每项 512 位）。六项都从原成片单独构造并重读 MP4。可用 `last.check_video` 省略 `--condition` 复跑七项条件（含原片）。[替换消息的逐项记录](../results/endpoint_writer_replacement_attacks_paper003.json)

### 测量水印引起的画面变化

如果想同时测量画质，首次执行上面的 `last.smoke` 命令时去掉 `--marked-only`。程序运行一次扩散采样，再分别解码写入前后的潜变量，在同一输出目录生成 `reference.mp4` 和 `marked.mp4`。在 CPU 上比较这两个成片：

```bash
python -m last.quality --run "$mine/run" --output "$mine/paired-quality.json"
```

程序在评分前用生成记录核对两条 MP4 的 SHA-256 摘要。如果只有两条视频文件，仍可用 `--reference` 和 `--marked` 分别指定路径，自行确认配对关系。PSNR 衡量像素误差，SSIM 衡量局部结构相似度，两者越高表示越接近参考画面。下面的中文消息回写样例使用回写目录里的配对参考，逐帧复算得到 PSNR 30.049 dB、SSIM 0.93070。这两项衡量画面保真度，闪烁等动态变化还需单独评价。

### 在同一段生成内容上更换消息

首次运行 `last.smoke` 时加上 `--save-endpoint`，并保留其私有输出目录。这样会额外保存扩散采样结束时的潜变量。之后可以沿用相同画面内容、模型和密钥，替换 64 字节消息，再次解码并导出新的水印 MP4，省去重新运行 50 步扩散采样的时间。只有最终 MP4 时，请使用前面的提取流程。

```bash
python -m last.writer_replay --run "$mine/run" --model-dir "$model" \
  --message-file /path/to/another-64-byte-message.bin --output "$mine/second-message"
```

这里的 `$mine/run` 必须是首次就带 `--save-endpoint` 的生成目录。回写只需解码器；`$model` 可指向包含相同 `vae/` 文件的目录。新保存的终点会记录这些文件的摘要。旧终点若要换目录，需让原模型目录可读，以便逐文件核对。新的成片路径是 `$mine/second-message/marked.mp4`，可使用原密钥盲提取。该操作仍需视频解码器重新渲染画面；输出文件的像素和旧成片可能不同。

在 Hunyuan 图生样本 `paper-003` 上，我们复用同一个生成终点和密钥，把消息换成“我的第一段视频”。回写后的 65 帧 MP4 经独立盲提取，改变的 250 位全部读对，保留的 262 位也全部读对，解出的 21 个 UTF-8 字节与原文一致。共享服务器上 CPU 回写约 19 分钟，原片提取约 37 分钟。[单样本实测记录](../results/custom_text_endpoint_cpu.json)

对同一成片运行 `--condition drop --video-id paper-003 --map-seed 0`，随机删除 30 帧后只读对 270/512 位。正文读对 87/168 位，补零区域读对 183/344 位，输出无法解码为有效的 UTF-8 文本。这个例子有 344 位补零，即使始终输出零也能碰对 429/512 位。评估文字应用时应同时检查解出的文字，比较方法时使用论文冻结的消息。[删帧实测记录](../results/custom_text_endpoint_cpu_drop.json)

### 在自己的同一条视频上比较写入强度

已有开发集可以帮助判断是否值得为自己的视频加大写入强度。下表的五档均取同一批 12 条视频。随机删帧每档有 12 次，每次删除 30 帧；最后一列覆盖每条视频的六种攻击，共 72 次，原片不计入。

| 基础间隔 μ | 平均 PSNR（dB） | 随机删帧后读对位数（共 6,144 位） | 六种攻击下完整恢复的消息数 |
|---:|---:|---:|---:|
| 0.1 | 38.54 | 3,250 | 0/72 |
| 0.25 | 37.59 | 3,655 | 2/72 |
| 0.5 | 35.91 | 4,357 | 19/72 |
| 0.75 | 34.29 | 4,806 | 33/72 |
| 1.0 | 32.79 | 5,019 | 39/72 |

从 0.5 提高到 1.0 后，12 条视频的 PSNR 都下降了。随机删帧后有 11 条读对了更多位，1 条减少；五档在这项攻击下均为 0/12 条完整恢复。下列命令可从归档数据直接复算各档结果。

```bash
PYTHONPATH=src python tools/development_margin_recovery.py --cells results/development_margin_twelve_videos.json
```

如果首次生成时加了 `--save-endpoint`，可以复用终点、密钥和消息，单独改变写入的基础间隔 `mu`。间隔越大，对相应秘密方向上的系数要求越高。下面在同一条视频上分别用论文扫描中的 0.25 和 0.5 写入，再用相同的随机删帧位置评测，无需重新运行扩散采样。

```bash
for mu in 0.25 0.5; do
  out="$mine/replay-mu-$mu"
  python -m last.writer_replay --run "$mine/run" --model-dir "$model" --mu "$mu" --output "$out"
  python -m last.check_video --video "$out/marked.mp4" --video-id kayak-42 --condition drop \
    --map-seed 0 --family hunyuan --model-dir "$model" --key "$mine/secret.key" \
    --message "$mine/message.bin" --output "$out/drop-check"
  cat "$out/drop-check/summary.md"
done
```

首次生成时若同时导出了无水印参考视频，还可在上述循环内运行 `python -m last.quality --run "$out" --output "$out/quality.json"` 比较两档强度的画质。每一档都需要重新解码和提取。复算论文已有的五档强度曲线只需读取归档数据，见[强度扫描实验](ABLATIONS.md#completed-development-margin-sweep)。

同终点回写在 Hunyuan 图生样本 `paper-003` 上也做了实测。在相同的 35 帧随机删除结果上，0.25 档读对 278/512 位，0.5 档读对 334/512 位，两档都未完整恢复。两档 PSNR 分别为 31.695 和 30.169 dB，SSIM 为 0.94581 和 0.93209。两档逐帧核对均匹配同一组保留位置。[同终点 CPU 回写与盲读记录](../results/hunyuan_i2v_cpu_margin_pair_paper003.json)

## 在 CPU 上核对已有结果

仓库里有 Hunyuan 和 Wan-2.2 的逐样本记录。以下命令只需 Python 3.10，可直接在仓库根目录运行。每张表都取冻结清单的前三个样本，列出 LAST 和 LFG 在原片及六项攻击下分别读对多少位。每格分母为 3 × 512 = 1536 位，括号内给出完整恢复的消息数。

```bash
for family in hunyuan wan22; do
  for mode in i2v t2v; do
    report="results/${family}_${mode}_paired_primary_first_three.json"
    if [[ "$family/$mode" == "hunyuan/i2v" ]]; then
      report=results/hunyuan_i2v_primary24.json
    fi
    echo "$family/$mode"
    PYTHONPATH=src python tools/matched_primary_methods.py --family "$family" --mode "$mode" \
      --methods last lfg --first 3 --reports "$report"
  done
done
```

例如，Wan-2.2 图生视频随机删帧后，LAST 读对 978/1536 位，LFG 读对 1077/1536 位；在同模型的文生视频中，两者分别读对 1149/1536 和 1050/1536 位。这四格均为 0/3 条消息完整恢复。读者可以更换视频生成方式查看差异；三个样本仅作演示。

[五种方法的同样本对照](../results/five-method-paper291.md)使用同一个 Hunyuan 图生样本 `paper-291`。每种方法各自生成水印视频，每格分母为 512 位。原片、噪声、压缩、模糊和随机删帧都有五种方法的结果。每一行都固定为同一条视频。`unscored` 表示该方法在该条件下缺少已核验的读数，其余方法仍列出实测值。用以下命令可从逐样本记录重建此表。

```bash
PYTHONPATH=src python tools/matched_primary_methods.py --family hunyuan --mode i2v \
  --video-id paper-291 --methods last lfg sigmark videomark videoshield --reports results/hunyuan_i2v_primary_slice291.json \
  results/hunyuan_i2v_sigmark_videomark_paper291.json results/hunyuan_i2v_videoshield_slice291.json
```

在这个样本中，随机删 30 帧与连续删 30 帧都留下 35 帧。按原视频从 0 开始编号，随机删帧后 LAST 选中的两个四帧窗口分别来自画面 `27,28,29,31` 和 `34,35,36,38`，两者都跨越原始组边界，各自有 0 帧属于预测组。纠错前后均读对 250/512 位。连续删帧后选中的六组都完整且编号正确，纠错前后均读对 466/512 位。这个例子展示了两个可以分别核查的问题：分组是否对齐，以及对齐后保留下来的信号能否恢复整条消息。
### 用 CPU 核对固定 20 样本

下面使用正式 Hunyuan 图生清单的前 20 个编号（`paper-000` 至 `paper-019`）。两种方法各自生成带水印的视频，每条携带 512 位消息。运行以下命令即可从归档读数重算表格，无需模型或 GPU。

```bash
PYTHONPATH=src python3 -S tools/matched_primary_methods.py --family hunyuan --mode i2v \
  --methods last lfg --first 20 --reports results/hunyuan_i2v_primary24.json
```

| 条件 | LAST 正确位 / 10240 | LFG 正确位 / 10240 | LAST 整串恢复 / 20 | LFG 整串恢复 / 20 |
|---|---:|---:|---:|---:|
| 原片 | 10240 | 9971 | 20 | 6 |
| 噪声 | 10144 | 9455 | 14 | 0 |
| 压缩 | 9976 | 9696 | 7 | 1 |
| 模糊 | 10199 | 9688 | 16 | 0 |
| 随机删帧 | 7671 | 6787 | 0 | 0 |
| 插帧 | 8926 | 6094 | 2 | 0 |
| 连续删帧 | 10080 | 7885 | 10 | 0 |

例如随机删帧后，LAST 的比特准确率约为 74.91%，但 20 条消息均有错误。该表只覆盖一种模型和生成方式。
