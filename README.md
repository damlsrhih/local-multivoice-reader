# 本地多角色有声书

在 Windows PowerShell 中运行。输入是本地 TXT 或 ZIP。DeepSeek 接收角色识别和剧本标注所需的文本，CosyVoice 在本机生成语音，FFmpeg 输出适用于有声书播放的 AAC/M4A 文件。

## 开始使用

已经配置好的工作目录可以直接处理两卷。程序会按需启动随项目安装的 CosyVoice 服务。

~~~powershell
.\.venv\Scripts\python.exe -X utf8 main.py --limit 2
~~~

首次从仓库安装时，需要 Git、Python 3.13 和一个配置好的私有 Git 远端。

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_tts.ps1
~~~

在新建的 .env 中填写密钥。示例保留需求指定的主机和模型名。实际连通 DeepSeek 官方服务时，设置 DEEPSEEK_BASE_URL=https://api.deepseek.com 和 DEEPSEEK_MODEL=deepseek-chat。如账户可用模型变化，可单独修改模型名。[DeepSeek 接口文档](https://api-docs.deepseek.com/)

安装脚本把 CosyVoice 源码、Python 3.11、CUDA 版 PyTorch 和 Fun-CosyVoice3-0.5B-2512 放到 runtime。下载和解压会占用数 GB 空间。服务仅监听 127.0.0.1:9880。已有兼容服务时，可以在 .env 设置 LOCAL_TTS_URL 并直接使用主程序。程序从 FFMPEG_PATH、系统 PATH、虚拟环境中的 imageio-ffmpeg 依次寻找 FFmpeg。[CosyVoice 上游项目](https://github.com/FunAudioLLM/CosyVoice)

## 队列与恢复

~~~powershell
# 导入压缩包并拆卷。也可以直接把多个 TXT 放入 input。
.\.venv\Scripts\python.exe -X utf8 main.py --import-zip .\novel_utf8.zip --prepare-only
# 仅扫描输入并查看队列进度
.\.venv\Scripts\python.exe -X utf8 main.py --prepare-only
# 按顺序完成所有待处理卷，每完成一卷即同步
.\.venv\Scripts\python.exe -X utf8 main.py
# 本次仅生成一卷并暂缓推送
.\.venv\Scripts\python.exe -X utf8 main.py --limit 1 --no-sync
# 从队列第 8 卷开始，之前的进度可随时恢复
.\.venv\Scripts\python.exe -X utf8 main.py --start-volume 8
# 单独同步
.\.venv\Scripts\python.exe -X utf8 git_auto_sync.py
~~~

| 路径 | 用途 |
| --- | --- |
| input / queue | 原文与顺序编号的 UTF-8 分卷 |
| workspace/queue.json | 每卷来源、编码、字符数、章节数及 SHA-256 |
| workspace/voice_mapping.json | 按源文件记录角色、音色 ID、参考音频路径 |
| voices | 可选的自备 WAV，每个文件提供一种音色 |
| workspace/references | 自动生成的 Windows 桌面语音参考样本 |
| workspace/jobs | 每卷的章节剧本、分块检查点及临时 WAV |
| state.json | 各卷完成状态、批次名称及待同步标记 |
| dist_audio | 完成的批次，每批含 M4A 和文件顺序、章节范围清单 |
| workspace/library | 全书本地归档，按卷保存，独立于 Git 的 850 MB 滚动清理 |
| workspace/tts-server.log | 随项目启动的 CosyVoice 服务日志 |

读取顺序为 UTF-8（可带 BOM）、GB18030（含 GBK），也识别带 BOM 的 UTF-16。重复出现的同一卷名前缀用于识别章标题。缺少卷标题时，以章号重置或累计达到 100,000 字符后的下一章为界。缺少章界的长文本保留为一个逻辑章，剧本和音频阶段仍会分块。

同一本书的前两个章节用于建立角色表。后续遇到新人物会补充分配。模型标注连续原文片段的说话人和情绪，程序回填原文，核对非空白字符顺序，再保存只含 speaker、instruct、text 的 JSON 数组。按 Ctrl+C 中断后，重复原命令即可沿用已验证的剧本块和 WAV。相同来源、相同内容的卷使用稳定标识，新增输入导致队列重新编号时仍可识别。

在 .env 设置 START_VOLUME 可固定起始队列编号。命令行 --start-volume 优先。之前尚未完成的卷显示为 deferred，切回较早的编号即可恢复。--limit 从起始编号之后的待处理卷中计数，包含起始卷。

在本机 CUDA 环境中设置 TTS_BATCH_SIZE=4，重启服务和主程序后可并行解码四句。程序按相近长度分组，使用各自的音色和上下文，按剧本顺序拼接。GPU 合成当前章时，DeepSeek 会提前处理下一章。默认 TTS_BATCH_SIZE=1 适用于串行模式。服务遇到批量加速异常时会尝试使用标准推理。语音切片时长显著异常时会自动重试，时长检查无法识别全部读音错误。

音色分配优先采用 voices 中按文件名排序的独立录音。使用随项目安装的 CosyVoice 且未提供录音时，旁白默认使用随模型源码提供的中文参考音频和清亮的动漫少女声指令。其余角色使用本机已安装的桌面语音，以不同音高和语速生成参考样本。系统语音较少时，同源角色的听感可能接近。

可在 voice_mapping.json 中把角色的 reference 改成自己的 WAV 相对路径，建议使用 3～10 秒、至少 16 kHz 的单人清晰录音。角色的 style 字段用于指定固定声线，长句会同时采用剧本中的情绪指令。更换风格后，下一次合成会自动为相应角色生成新切片。已完成的批次保留其生成时的声音。

## 音频输出

默认语速为 1.10 倍。可在 .env 中设置 SPEECH_SPEED（0.5～2.0）。FFmpeg 在整卷打包时统一变速并保留音高，预先补偿角色切换的停顿。断点续跑会沿用原速 WAV，并将本次的速度应用于整卷。

客户端调用 POST /inference_instruct2，使用 multipart 字段 tts_text、instruct_text 和 prompt_wav。支持原始单声道 16 位小端 PCM，以及 RIFF/WAVE；原始 PCM 的采样率由 TTS_SAMPLE_RATE 指定。超时、限流、服务暂时不可用和残缺返回会重试，已合成的片段按内容与参考音频缓存。

相邻台词由同一角色朗读时直接拼接，角色变更时停顿 0.5 秒，旁白与角色切换时停顿 0.7 秒。程序按实际采样数规划分包，对每个成品执行两遍 loudnorm 测量与编码，目标为 −16 LUFS，单声道、24 kHz、AAC 48 kbps。码率是编码器目标值，播放器显示的平均值会略有浮动。

优先在章节边界打包，单章过长时沿台词边界切分。程序按实际编码字节数调整尚未发布的分包，超过十进制 20 MB 时重新切分。卷很短或可用边界不足时，个别包可以小于 15 MB。每卷独立发布。

后期最多并行编码四个独立分包，按剧本顺序发布。每个完整编码的分包暂存于对应卷的 encodes 目录，中断后校验切片标识、修改时间、帧数、停顿与语速来复用，整卷归档后清理。

## Git 同步及容量

在专用仓库 main 分支运行。同步范围为项目源码、安装文件、使用说明和已完成的音频批次。原书、密钥、剧本、状态、模型和 WAV 均保存在本地。仓库应允许所有者更新 main 以及执行带租约的强推。

自动提交前检查暂存区是否含有本地配置的 DeepSeek 密钥。自动推送前用 Git 凭据查询 GitHub 仓库，确认目标仓库为私有才推送。无法确认时保留待同步状态，本地生产继续。对官方 api.deepseek.com 的请求如发生连接错误，会在原有重试后尝试直连，其他地址保持原有连接设置。

dist_audio 总量超过十进制 850 MB 时，按 UTC 批次生成时间从旧到新淘汰完整批次。临时工作树使用 git checkout --orphan 创建单提交快照。推送以远端原提交为租约，成功后更新本地 main、移除过期文件。失败可重试，恢复记录在 workspace/sync.json。已淘汰卷仍为已完成，避免重新合成。常规提交的可达历史超过 925 MB 也会压缩。

850 MB 是本工具管理的音频预算。其他分支、标签、服务端引用和 GitHub 的垃圾回收会影响远端实际占用，因此无法保证托管端每一刻都低于 1 GB。

## Windows 无人值守生产

完成 `main.py --prepare-only` 后，运行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_book.ps1`。任务以当前用户的普通权限运行，沿用 .env 中的 START_VOLUME。登录时和每两分钟由 Windows 检查启动，已有实例时不重复运行。运行期间请求系统保持唤醒，允许显示器熄屏。关机期间不工作，重新登录后续跑。

守护进程每 10 秒检查一次进度。连续 8 分钟没有新切片、剧本块、检查点或编码进度时，重启本项目的工作进程和本地语音服务。工作进程异常退出后先等 20 秒重试，同一位置连续失败三次后让后续卷先运行，单卷退避最长 30 分钟，次数不限。局部标注或台词校验失败时保留其他章节，补齐后才发布整卷。Git 同步异常保留待同步标记，后续卷结束时重试，队列清空后每五分钟重试。识别到仓库容量用尽或全部同步完成后自动注销计划任务。

本地运行记录在 `workspace/supervisor.log`，进程心跳和待重试的卷在 `workspace/supervisor.json`，章节进度在 `state.json`。守护进程退出后外层启动器会在 15 秒后重启它，并按进程号、启动时间和命令行找回仍在合成的任务。

## 验证

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest -v test_pipeline test_supervise
~~~

测试使用临时目录、模拟 HTTP 服务、真实 FFmpeg 和一次性 Git 裸仓库，覆盖拆卷、角色切换、音频流重试、编码、卷数限制、跳过已完成项、推送及单提交历史重建。
