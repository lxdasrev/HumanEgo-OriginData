# OriginData 双臂夹爪转换

在本仓库根目录运行。使用 OriginData 发布的 `lerobot` 数据和左头戴相机，保留原来的 Aria 入口。转换不需要其他 HumanEgo 项目、Ego2Robot 或 FastWAM。

## 环境和权重

建议使用独立环境。纯数据转换需要 PyAV 解码原视频来取得真实 PTS，不需要模型。

```bash
python -m pip install -r requirements-origindata.txt
python -m preprocess.OriginDataPreprocess --input /data/OriginData --episode 464 --data-only --output-dir /data/origin_check
```

两种视频模式都要安装与本机 CUDA 匹配的 PyTorch、torchvision，再安装以下依赖。

```bash
python -m pip install opencv-python mediapipe Pillow
mkdir -p weights/mediapipe third_party
```

快速模式使用本项目的 Grounding DINO、SAM2 和 LaMa。ONNX Runtime 可按服务器驱动选择 GPU 版。CPU 版也能运行 LaMa，耗时会增加。避免同时安装两个 ONNX Runtime 包。

```bash
python -m pip install 'transformers>=4.45,<5' huggingface-hub python-box imageio tqdm onnxruntime
python -m pip install 'git+https://github.com/facebookresearch/sam2.git'
```

质量模式使用支持 CUDA 的 SAM3 和 ProPainter。建议单独建环境，根据 SAM3 版本安装相应 Python、PyTorch 和 CUDA。以下命令从仓库根目录执行，SAM3 使用提供 `build_sam3_video_predictor` 的版本。ProPainter 直接从指定目录加载，依赖按其仓库要求安装，保留和 SAM3 兼容的 torch 版本。

```bash
git clone https://github.com/facebookresearch/sam3.git third_party/sam3
git clone https://github.com/sczhou/ProPainter.git third_party/ProPainter
python -m pip install -e third_party/sam3
python -m pip install einops timm tqdm imageio scikit-image
```

按各模型的许可和访问要求获取权重。默认目录如下，可用 `--weights-dir /path/to/weights` 替换整个根目录。推理入口只读取本地权重，缺少选定模式的必要组件时退出。

```text
weights/
  mediapipe/hand_landmarker.task         两种模式
  grounding-dino-tiny/                   fast，完整 IDEA-Research/grounding-dino-tiny
  sam2/sam2_hiera_tiny.pt                fast
  lama/lama_fp32.onnx                    fast
  sam3/sam3.pt                           quality
  propainter/raft-things.pth             quality
  propainter/recurrent_flow_completion.pth
  propainter/ProPainter.pth
```

## 批量转换

```bash
python -m preprocess.OriginDataPreprocess --input /data/OriginData
python -m preprocess.OriginDataPreprocess --input /data/OriginData --episode 464 --episode 670 \
  --output-dir /data/fast_original --inpaint-mode fast --gripper-mode original
python -m preprocess.OriginDataPreprocess --input /data/OriginData --episode 464 \
  --output-dir /data/quality_fusion --inpaint-mode quality --gripper-mode fusion
python -m unittest preprocess.test_origindata
```

默认遍历所有 episode，输出到同级 `OriginData_humanego/episode_XXXXXX/`。两个模式参数独立，默认 `fast` 和 `fusion`。每次更换模式请用新输出目录。临时目录位于输出目录下，完成时序和数据检查后按段发布。已有目录不覆盖，失败会记录并继续，任一失败时最终退出码非零。

- `original.mp4` 优先复制完整源文件或重新封装对应区间。共享分片无法按关键帧精确切割时重新编码，处理方式记录在 HDF5 属性 `original_video_method`。
- `original_overlay.mp4` 和 `inpainted_overlay.mp4` 共用线框。实线为通过重投影检查的三维夹爪，虚线为近似位置。无定位依据时留空。手、前臂与腕带按侧处理，掩膜可用时即使夹爪无法定位也可擦除。自动保护接触区附近的结构边缘和高光，透明物体、强遮挡仍可能产生残留或误擦。
- `gripper_data.h5` 和 `language.json` 同时保留源语言事件和逐帧 UTF-8 JSON。`--data-only` 只生成这两项，省略投影、去手标记。

快速模式共享 SAM2 编码，单独提示手指、腕部和前臂。质量模式用 SAM3 分别跟踪人、手、手腕、前臂、腕带、手表、腕部传感器和袖口，结合腕部方向、邻帧运动与前臂连接关系分配侧别。SAM3 在连续坐标段内每块最多 400 帧，重叠 50 帧，缩略视频按帧号和 PTS 与渲染流核对。

两种模式分别检查手、前臂和佩戴设备。某部位缺失或面积低于邻近 11 帧中有效面积中位数的一半时，最多恢复 3 帧。要求同侧两端均有直接观测、双向光流结果一致且当前颜色相符。补标、时间异常和 SLAM 切换会阻断传播。接触区缩小膨胀范围，保留连续结构边缘、邻帧支持的纹理和高光。遮挡下的真实背景有时无法恢复。

### 视频参数和掩膜预览

```bash
python -m preprocess.OriginDataPreprocess --input /data/OriginData \
  --output-dir /data/OriginData_quality_v2 --episode 464 --episode 7370 \
  --inpaint-mode quality --gripper-mode fusion --propainter-max-side 960 --mask-preview
```

- `--propainter-max-side` 只影响质量模式的内部修补分辨率。640、960（默认）、1280 对应初始分块长度 100、48、28 帧，重叠 20、9、5 帧。显存不足时先缩短分块，再降低分辨率，后续块继续使用回退配置。日志打印实际推理尺寸，输出保持原分辨率。修补失败时保留原画与线框。
- `--mask-preview` 额外生成与正式视频同帧、同 PTS 的 `mask_preview.mp4`，默认关闭，不能与 `--data-only` 同用。红色表示左侧，蓝色表示右侧，黄色为腕部设备，紫色为光流恢复像素，绿色为保护区。预览显示提交给修补模型的区域，修补是否成功需看 `inpaint_valid_by_side`。该标记不能保证画面完全无残留。
- HTML 查看器显示定位来源及直接投影失败原因，兼容无诊断字段的旧文件。仅供方二维点可用时，按两指尖中点定位，手腕出画时可用其余可见掌指关节估计方向。此类结果始终为虚线，开口仍取该帧的 `jaw_width_m`，无足够依据时留空。

## 数据与标定

每段 T 帧。双侧按左、右排列，四路按左拇、左食、右拇、右食排列。夹爪局部 −X 对应拇指，+X 对应食指。`original` 用指根连线，`fusion` 以开合和方向一致性加权融合指根、指尖连线。两种模式使用相同的三维指尖中点与连续开合。相机配准仅影响绘制。

| HDF5 字段 | 形状 | 定义 |
| --- | --- | --- |
| state | T×14 | 每侧世界位置 m、旋转向量 rad、当前开合 |
| action | (T−1)×14 | 世界位置差、rotvec(R_end R_startᵀ)、结束帧开合 |
| gripper_pose_world | T×8 | 每侧世界旋转 xyzw，位置见 state |
| fingertip_distance_m、jaw_width_m | T×2 | 指尖距离、绘制宽度，单位 m |
| fingertip_force_mN、fingertip_force_valid | T×4 | 原始 float32 估计力及逐通道有效性，无效值仍保留，缺失为 NaN |
| pose_valid、action_valid | T×2、(T−1)×2 | 无效侧对应七维为 NaN，训练前先处理 NaN 再按侧使用掩码 |
| projection_mode、projection_valid、projection_interpolated、reprojection_error_px | T×2 | 0 留空、1 可靠、2 近似三维、3 近似二维。另存可靠性、插值和像素误差 |
| projection_source | T×2 | 0 留空、1 全图 RGB、2 局部 RGB、3 已验证标定、4 邻帧、5 插值、6 RGB 二维、7 供方二维、8 局部掌点 |
| projection_failure_reason | T×2 | 直接投影结果。0 成功、1 未检测、2 姿态无效、3 缺二维参考、4 可用点不足、5 指尖不可见、6 配准未通过、7 线框出画、8 投影异常。后续补画保留原失败原因 |
| mask_recovered_by_side、wearable_mask_by_side | T×2 | 提交修补的掩膜是否包含光流恢复区域、腕部设备区域 |
| inpaint_valid_by_side、inpaint_valid | T×2、T | 实际应用修复的侧别、所有在场手均处理且至少有一侧成功 |
| task_index、language_persistent | T | 任务索引和该行完整标注 |
| frame_index、source_frame_index、source_row_index | T | 片段内序号、供方源帧号、Parquet 的 index |
| source_timestamp_ns、video_pts_ns | T | 采集时间、相对视频显示时间，各自保留 |
| slam_frame_id、world_segment_id | T | 原始 SLAM 帧号及连续世界坐标段 |
| action_start_frame、action_end_frame、dt_ns | T−1 | 动作起止索引及原始采集时间差 |

使用 episode_index 与 frame_index 关联，源帧号可能回绕。采集时间非递增、超供方间隔阈值或 SLAM 帧号回绕时切段，跨界动作无效。若世界系发生未在帧号和时钟中体现的静默重定位，需另行提供边界信息。其他质检字段保留供方原值。取动作结束时的力使用 `fingertip_force_mN[action_end_frame]`。

默认配置见 `cfg/preprocess/base/OriginData.yaml`。头部固定变换暂取单位阵，开合按 0.033 至 0.100 m 映射并裁剪到 [0,1]，虚拟宽度 0 至 0.085 m。以上为初始假设，使用实测标定时通过 `--calibration` 指定完整 YAML 或 JSON。自动投影从相机绑定读取 K_left，基于实际画面手点检验，整图漏检时按供方二维关节框在原图上局部重试，仍须按手掌位置匹配左右侧，必要时剔除两指尖后拟合 PnP。1920×1080 下中位误差上限 12 px、指尖最大误差上限 25 px，随分辨率缩放。已验证的手动配置可在 `projection_profiles` 下按 calibration_id 提供同名的 calibration_id、verified_on_video、view_from_supplier、resolution 和 distortion。

可选 `--mask-overrides DIR` 读取 `DIR/episode_XXXXXX.npz`。补标使用 frame_index、source_timestamp_ns、side（0 左，1 右）和 masks（N×H×W，原分辨率布尔或 0/1/255）。保护区域使用 protect_frame_index、protect_source_timestamp_ns 和 protect_masks。两组独立可选，重复索引、帧号或时钟错位时报错。

## 离线三维查看器

在转换环境里安装 Plotly。将第二个路径换成已有导出中的 HDF5 路径。

```bash
python -m pip install plotly

python -m preprocess.OriginDataVisualize \
    --source /data/OriginData \
    --gripper /data/OriginData_humanego/episode_000464/gripper_data.h5

python -m preprocess.OriginDataVisualizeOriginal \
    --source /data/OriginData \
    --gripper /data/OriginData_humanego/episode_000464/gripper_data.h5
```

默认在 HDF5 同目录分别生成 `hand_gripper_3d_with_video.html` 和
`hand_gripper_3d_original_only.html`。前者嵌入原视频和两路叠加视频，后者只嵌入原视频。
两者都可用 `--output /path/to/view.html` 指定输出，或用 `--original-video /path/to/original.mp4`
指定另一份帧数和 PTS 完全匹配的原视频。HTML 可以单独复制到 Windows，用新版 Edge 或 Chrome 离线打开。

三维图使用当前 SLAM 段的世界坐标，视频保持头戴相机视角。用滑块或单步按钮对比同一帧，
拖动和滚轮可联动调整两幅三维图的视角。动作有效性对应进入当前帧的动作。
缺失视频显示占位提示，纯数据导出也可查看三维回放。已有视频如果与 HDF5 帧数或 PTS 不一致，
查看器会报出首个不一致的帧。生成页面只需要已有数据产物和源数据，不加载视频转换模型。
