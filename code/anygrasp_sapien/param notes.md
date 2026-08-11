# **SAPIEN/PhysX 接触&约束参数全表 (基于本机 SAPIEN 3.0.3 的真实** **API** **表)**

先说清楚我给每个参数打的 **sim2real 三色标签**,这正是我们逐条过时的判据:

- 🔴 **真值型(Plant)**:对应真实/厂商可测量的物理量,必须对齐真机、默认冻结。改它=直接动 sim2real gap。
- **🟠 接触几何/数值型**:不像摩擦、质量那样有明确"真机可测值"可对齐(🔴),也不是"越高越准"的纯求解器旋钮(🟡)。它们**塑造接触行为本身**(接触带宽、回弹门限、接触斑半径),调它=直接改接触手感,需要**标定/谨慎选**而不是随手设。典型:`contact_offset`、`rest_offset`、`bounce_threshold`、`patch_radius`、`max_depenetration_velocity`。
- 🟡 **求解器保真型**:没有"真值"可对,但**调低会加大 gap**(欠解=假物理)。原则是算力预算内尽量往"更准"推,不是往某个数靠。
- 🟢 **中性/容量/数据侧**:性能、显存、控制率。可自由设(唯一例外 `control_freq` 必须=训练率 20Hz)。

## **环境层**

###  **层级 a — 引擎/求解器全局(**`PhysxSceneConfig` **+ timestep) → 环境层**

| 参数                            | 含义                                                    | 默认(ManiSkill/本任务) | 标签                                                         | 状态                                                         |
| ------------------------------- | ------------------------------------------------------- | ---------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| sim_freq  → timestep            | 物理子步率,timestep=1/sim_freq                          | 默认  200Hz            | 🟡 越高越准                                                   | ✅锁定默认200hz                                               |
| control_freq                    | 策略/动作率(每控制步含  sim_freq/control_freq 个物理步) | 20                     | 🟢  但必须=训练率                                             | ✅锁定                                                        |
| solver_position_iterations      | TGS 位置迭代数                                          | 24                     | 🟡 ManiSkill  官方注释白纸黑字——"15 平衡速度/精度;需要稳定抓握时 ≥20"。 训练变慢,但有限:代价只落在求解器阶段,不是整步。16→24  是 +50% 位置迭代;求解器约占子步的 30-50%,所以整步 ~+15-25%。 teleop 单环境完全无感;大批量 RL 约 +15-25%  求解器时间 | ✅锁定，子任务策略要能直接拼进长程任务,所以采集/子任务训练/长程训练必须同一套动力学 |
| solver_velocity_iterations      | TGS 速度迭代数                                          | 8                      | 🟡  位置迭代后再解速度层(收尾反弹/穿透速度),抑制接触后的残余速度抖动。默认 1 偏少,接触密集场景常用 4-8。 同样只在求解器阶段,vel 迭代比  pos 便宜。 | ✅锁定，子任务策略要能直接拼进长程任务,所以采集/子任务训练/长程训练必须同一套动力学 |
| contact_offset                  | 接触生成距离带(开始算接触的间隙)                        | 1mm                    | 🟠  接触带宽,偏大=提前/发软,偏小=漏接触穿模                   | ✅锁定，实测下来拧瓶盖在1mm  contact_offset下不会穿模，理论上我们剩余任务的操作也都是慢速操作，不会导致穿模。 |
| rest_offset                     | 静止时两面分离量                                        | 0                      | 🟠 接触几何，0.0 =  两面在真实几何接触点静止,最忠实物理       | ✅锁定                                                        |
| bounce_threshold                | 相对速度低于此值时忽略回弹(m/s)                         | 2                      | 🟠 与  restitution 联动。相对法向速度低于此值的碰撞直接当无回弹处理 | ✅锁定，只有哪天故意做"会弹的物体"(如扔球落地)才需回头调它。  |
| enable_tgs                      | 用 TGS 求解器(vs  PGS),更抗穿透                         | TRUE                   | 🟡 保持 True，比老  PGS 对关节体、刚性接触、大质量比都更稳更准,基本无坏处(单次迭代略贵,但收敛更好常常反而省迭代)。 | ✅锁定(且显式写死)                                            |
| enable_pcm                      | 持久接触流形(更准的接触点)                              | TRUE                   | 🟡 保持  True，跨步缓存接触点,多点接触更准更稳、摩擦斑更实、抖动更少。标准最佳实践,开着,显式写死。 | ✅锁定(显式)                                                  |
| enable_friction_every_iteration | 每次迭代都算摩擦(更准)                                  | TRUE                   | 🟡 保持  True，每次求解迭代都算摩擦(而非只算一次)→ 摩擦更准、更贴真实。 | ✅锁定                                                        |
| enable_ccd                      | 连续碰撞检测(防高速穿模)                                | 改为TRUE               | 🟡  高速抛接才需，普通(离散)碰撞检测只在每个子步末位置查重叠。一个又薄又快的物体可能在两个子步之间整个穿过另一个薄物体,采样时刻从没重叠过→漏检穿模。CCD  会沿运动扫掠整段轨迹去逮这种。 | ✅锁定，防止如倒水时的粒子穿模                                |
| enable_enhanced_determinism     | 子场景互不干扰的确定性                                  | TRUE                   | 🟢  保证结果可复现——不管并行子场景怎么批处理,远隔的并行环境彼此数值零干扰、多次运行 bit 级一致。但开启后会影响 | ✅锁定，默认开启。它保证的是"同硬件同配置同批次下"可复现,治不了  CPU 采↔GPU 训 的差异(那要靠两端同后端/同配置) |
| gravity                         | 重力矢量                                                | [0,0,-9.81]            | 🔴 真值(别动)                                                 | ✅锁定                                                        |
| sleep_threshold                 | 低于此动能的物体休眠                                    | 0                      | 🟢 性能,  关掉的代价:真正静止的物体也每步参与求解——但静止物体求解器几乎没活干,我们场景物体又少,成本可忽略。净效果:去掉一个潜在的假冻结伪影,减 gap。→ 锁  sleep_threshold = 0。 | ✅锁定，原先的默认值0.005会导致运动速度  < 10cm/s的物体进入休眠 |
| cpu_workers                     | CPU 碰撞过滤线程                                        | 0                      | 🟢 性能，CPU  仿真时用几个线程做碰撞过滤/宽相。0=不额外开线程。接触极多的场景多开几个能加速,但有线程开销。 | ✅锁定                                                        |
| spacing                         | 并行环境间距                                            | 5                      | 🟢 GPU  向量化时并行子场景之间的间距(米)，只在多环境 GPU 训练有意义——若一个环境里物体能伸出超过 spacing,会撞到邻居环境。5m  对桌面任务绰绰有余。单环境 teleop 无关。 | ✅锁定                                                        |
| GPU mem(8 项)                   | contact/patch/pair  缓冲容量                            | 见 GPUMemoryConfig     | 🟢  容量(溢出会丢接触→间接保真)                               | ✅锁定                                                        |
| SDF config                      | 三角网格 SDF 碰撞分辨率                                 | spacing 0.01           | 🟢 仅用 SDF  碰撞时，三角网格走 SDF(有向距离场)碰撞时的配置(spacing=SDF  网格分辨率越小越精但更吃内存/构建慢、subgrid_size、num_threads)。 | ✅锁定，保持默认不用。唯一未来可能相关:哪天想让瓶身螺纹做真凹面接触(而不是凸壳近似),SDF  是那时的备选路线 |

####  **8项** **GPU** **mem**

| 项                                  | 装什么            | 太小的后果                   |
| ----------------------------------- | ----------------- | ---------------------------- |
| temp_buffer_capacity                | 临时计算缓冲      | 溢出报错                     |
| max_rigid_contact_count             | 最大接触数        | 溢出→接触被丢(静默  gap!)/崩 |
| max_rigid_patch_count               | 最大接触斑数      | 同上                         |
| heap_capacity                       | 堆                | 溢出                         |
| found_lost_pairs_capacity           | 新增/消失碰撞对   | 溢出                         |
| found_lost_aggregate_pairs_capacity | 聚合对(新增/消失) | 溢出                         |
| total_aggregate_pairs_capacity      | 聚合对总量        | 溢出                         |
| collision_stack_size                | 碰撞栈            | 溢出                         |

- **contact(接触点)**:两形状接触的**单个点**(带法向+穿透量)。
- **patch(接触斑)**:同一对形状、共享同一接触平面/法向的**一组接触点**打包成一个斑(如面-面接触=1 个斑,内含 ~4-6 个点,斑内共享摩擦/法向数据)。所以 **斑数 ≤ 点数**,一个斑装多个点。
- `max_rigid_contact_count`=全仿真(所有并行环境**求和**)的最大接触**点**数;`max_rigid_patch_count`=最大**斑**数。
- **2^20/2^19 就是这两个** **GPU** **缓冲的容量上限**;超了报 "Contact/Patch buffer overflow" 并**静默丢接触**(=隐形 gap,所以灵巧手场景要顶高)。单环境 teleop 用默认都绰绰有余,这俩是**容量不是调优**,够用即可。

 **唯一保真相关的风险**:`max_rigid_contact_count`/`patch_count` 若溢出,接触会被**静默丢弃**=隐形 gap。灵巧手接触点极多,所以 bottle 已经把这俩顶到 2^20/2^19 是对的。 **建议**:**当容量对待**——设到"最坏情况不溢出"即可,不做调优。保持 bottle 现有加量;单环境 teleop 用默认也够。

### 层级 b — 全局兜底材质(`DefaultMaterialsConfig`)→ 环境层

| 参数                      | 含义                              | 默认 | 标签 |
| ------------------------- | --------------------------------- | ---- | ---- |
| default  static_friction  | 未显式设材质的 shape 的兜底静摩擦 | 0.3  | 🔴    |
| default  dynamic_friction | 兜底动摩擦                        | 0.3  | 🔴    |
| default  restitution      | 兜底回弹                          | 0    | 🔴    |

⚠️ 凡是没被显式赋材质的碰撞面(桌面、瓶身若漏设)都吃这三个值。是接触参数的隐形兜底,过表时要确认每个关键接触面**都有显式材质**、不落到 0.3。

## **仿真手层**

### **Sharpa Hand 参数**

#### **A. 接触面参数**

| 参数                                   | 现值(sharpa)                    | 性质 | 状态                                                         |
| -------------------------------------- | ------------------------------- | ---- | ------------------------------------------------------------ |
| 指垫  static/dynamic friction 摩擦系数 | 1.2 / 1.2                       | 🔴    | 待定，与物体摩擦经锁死  combine mode合成 → 目前以指垫为基准，去调物体的摩擦系数 |
| 指垫  restitution(弹性体软硬)          | 0.0(硬)                         | 🔴    | ✅已定默认硬,确认                                             |
| patch_radius /  min_patch_radius       | 0.005 / 0.002                   | 🟠    | 待定，摩擦接触斑半径,影响握持抗滚转;目前靠估值贴真实指垫接触面积 |
| hand  force_limit                      | 0.19–3.3 N·m(厂商 URDF  effort) | 🔴    | ✅抓握力天花板=真硬件,确认不动                                |

**摩擦系数：**真实世界里静摩擦系数 μ_s **确实 ≥** 动(滑动)摩擦系数 μ_k——"要先掰动它比让它继续滑更费劲"(stiction/黏滞)。硬材料 μ_s/μ_k 约 1.1-1.5,发黏的橡胶/硅胶能到 **~2**。所以 **2.0/1.0(比值 2)方向正确**,比值偏高但物理上站得住。

**注意：** 1.2/1.2 不是 Sharpa 官方值

**patch_radius / min_patch_radius** —— 没官方值，它不是手的规格,是 PhysX **接触求解器**的细节。

**作用**:真实的软指垫接触是一小块**面**(patch),不是点。PhysX 默认摩擦只作用在接触**点**上。

- **扭转摩擦** = 抵抗物体绕"接触法向"**原地打转**(想象手指按住一个硬币,硬币想在指腹下转)。
- **patch_radius** = 求解器**认为**这个摩擦"footprint"有多大 = **力臂**。最大抗扭力矩 ≈ μ · N · patch_radius。半径越大 → 越难被转动。
- **min_patch_radius** = 当实际接触很小(接近一个点)时,强制用的**下限**力臂——保证点接触也有基本抗扭。

待确认：是否要扭转摩擦（目前暂时保留 **patch_radius=0.005, min_patch_radius=0.002**）

查 MJCF 得到的支持:厂商指垫 **condim=3(默认，只有法向 + 2 个切向(滑动)摩擦，可抵抗滑动,但物体可在指尖自由自转、自由滚动)= 只建模滑动摩擦、完全不建模扭转/滚动摩擦**。所以原先的 10cm(凭空加巨大抗扭)**双重不合理**。真实指垫接触斑约 **3-5mm**。

建议:`patch_radius=0.005`(5mm)、`min_patch_radius=0.002`(2mm)。

代价:抓握不再"抗扭死锁",物体可被转/滚——但这才是真手行为。

物理量级估计(指垫压塑料的软接触斑约 2-5mm),将来有真机接触面数据再精修。

#### **B. 执行器 plant(已厂商锚定,确认冻结)**

| 参数              | 来源                            | 性质   | 状态  |
| ----------------- | ------------------------------- | ------ | ----- |
| 每关节 KP         | 厂商  MJCF <position kp>        | 🔴 冻结 | ✅锁定 |
| DAMPING(kd)       | 2·0.9·√(kp·armature)  厂商公式  | 🔴 冻结 | ✅锁定 |
| FORCE_LIMIT       | 0.19–3.3 N·m(厂商 URDF  effort) | 🔴 冻结 | ✅锁定 |
| FRICTIONLOSS      | 厂商 MJCF 关节干摩擦            | 🔴 冻结 | ✅锁定 |
| ARMATURE          | 厂商 MJCF 转子惯量              | 🔴 冻结 | ✅锁定 |
| SIM_HAND_KP_SCALE | 1.0(无补偿)                     | 🔴 冻结 | ✅锁定 |

### **Wuji Hand 参数**

#### **A. 接触面参数**

| 参数                                                  | 当前值                  | 性质 | 说明                                                         |
| ----------------------------------------------------- | ----------------------- | ---- | ------------------------------------------------------------ |
| 指尖  static/dynamic friction（与sharpa不同，无指垫） | 1.2 / 1.2               | 🔴    | 贴在  5 个 tip_link 上(没有 elastomer 软垫,是裸指尖)，故静摩擦系数也设成1.0。 设低摩擦学出的策略可以往高摩擦迁移，反之可能不行 |
| 指尖 restitution                                      | 0.0(硬)                 | 🔴    | ✅已定默认硬,确认                                             |
| patch_radius /  min_patch_radius                      | 0.005 / 0.002           | 🟠    | 与sharpa hand对齐                                            |
| force_limit                                           | 0.147–0.649 N·m(逐关节) | 🔴    | ✅厂商  MJCF forcerange 逐字搬                                |

#### **B. 执行器 plant**

| 项           | 值/来源                                | 性质   | 状态  |
| ------------ | -------------------------------------- | ------ | ----- |
| 每关节KP     | 0.18–0.69(厂商  MJCF gainprm)          | 🔴 冻结 | ✅锁定 |
| DAMPING(kd)  | 0.008–0.031(MJCF  biasprm)             | 🔴 冻结 | ✅锁定 |
| FORCE_LIMIT  | 0.147–0.649  N·m(MJCF forcerange)      | 🔴 冻结 | ✅锁定 |
| FRICTIONLOSS | 无(MJCF  未声明 → 忠实=0),≠ sharpa     | 🔴 冻结 | ✅锁定 |
| ARMATURE     | 0.0002(joint1=0.0005),MJCF  joint 默认 | 🔴 冻结 | ✅锁定 |
| KP_SCALE     | 无(wuji 直接用厂商 kp,不缩放)          | 🔴 冻结 | ✅锁定 |

**wuji 的 frictionloss = 0 是"忠实"而非"缺失"**

厂商 MJCF 没声明关节干摩擦,我们就不发明一个。但物理上齿轮传动不可能零干摩擦——**这是厂商模型的简化,不是我们的**。实际后果:wuji 手指比 sharpa 更容易被反驱(轻触就推开)。要不要按 sharpa 的量级估一个补上,是个可讨论项(但会偏离"厂商忠实"原则)。

### **Gripper 参数**

#### **A. 接触面参数**

| 参数             | 生效值                                | 来源                                      | 状态                        |
| ---------------- | ------------------------------------- | ----------------------------------------- | --------------------------- |
| static_friction  | 1.2                                   | 默认夹爪末端材质与 sharpa,  wuji 指尖类似 | ✅ 与sharpa, wuji对齐        |
| dynamic_friction | 1.2                                   | 同上(注意静=动)                           | ✅ 与sharpa, wuji对齐        |
| restitution      | 0                                     | 统一默认关闭                              | ✅ 合理(硬)                  |
| patch_radius     | 0.01                                  | 真机验证夹爪尺寸 + 参数估计               | ✅ 真实接触斑(指面 ~17mm 宽) |
| min_patch_radius | 0.005                                 | 同上                                      | 🚩🚩 同上                     |
| 材质贴附 link    | panda_leftfinger  / panda_rightfinger | 上游                                      | ✅ 位置正确(真有碰撞几何)    |

#### **B. 执行器 plant**

夹持力 = kp × (q_target − q_实际)     再被 force_limit 截断

| 参数                     | 生效值           | 来源                                               | 状态                             |
| ------------------------ | ---------------- | -------------------------------------------------- | -------------------------------- |
| gripper_stiffness  (kp)  | 2000             | saacLab 官方  FRANKA_PANDA_CFG(代码注释已写明出处) | ✅ 锁定                           |
| gripper_damping  (kd)    | 100              | 同上                                               | ✅ 锁定                           |
| gripper_force_limit      | 70  N ← 我们改的 | 真机持续抓握力(短峰值  140N);上游是 100N           | ✅  已对齐真机(有依据的一项)      |
| 关节  armature           | 未设(=0)         | —                                                  | 🚩 空白                           |
| 关节  friction(干摩擦)   | 未设(=0)         | —                                                  | 🚩 空白                           |
| URDF  <dynamics damping> | 0.3              | 上游 URDF                                          | 被 drive damping 100  覆盖       |
| effort(URDF)             | 100 N            | 上游 URDF                                          | 被我们的 70N 覆盖                |
| 行程                     | 0 – 0.04 m/指    | URDF  <limit>                                      | ✅ 真机 = 单指 40mm(总开口  80mm) |
| 最大速度                 | 0.2 m/s          | URDF                                               | ✅ 真机 50–100mm/s 同量级         |

## **Franka** 机械臂层

臂层默认 = **Franka** **阻抗****控制器**(`pd_joint_pos`)。参数分三组:

### **A. 执行器(默认****阻抗****)—— 真值,基本全冻结**

| 参数                 | 值                          | 来源                                  | 性质                             |
| -------------------- | --------------------------- | ------------------------------------- | -------------------------------- |
| impedance KP         | [240,240,240,240,100,60,20] | gello  FR3 真部署 ROS2 config         | 🔴  冻结(软手感=保真特征)         |
| impedance KD         | [20,20,20,10,10,10,5]       | 同上                                  | 🔴 冻结                           |
| arm  force_limit     | [87,87,87,87,12,12,12]      | Franka URDF effort(真)                | 🔴 冻结                           |
| gravity_compensation | TRUE                        | 模拟 libfranka 固件重力补偿           | 🔴 保真                           |
| gripper  force_limit | 70N                         | 真 Franka Hand 持续抓握力             | 🔴 冻结                           |
| gripper kp/kd        | 1000/100                    | 原厂占位(真手是闭位置伺服,不暴露刚度) | 🟢  无关紧要,force_limit 才是关键 |

### **B. 回退** **pd** **增益(非****阻抗****模式,如 pd_ee_delta_pose)**

现在从数采到训练统一使用 pd_joint_pos, pd_ee_delta_pose 暂时被舍弃。

`arm_stiffness=1e3 / arm_damping=1e2 / arm_force_limit=100`,**8 个 agent 各抄一遍**。

🟠 ManiSkill 原厂随手值、非真机;只在非阻抗模式生效。**重构去重**,值本身可留。

### **C. 臂 plant 物理**

| 参数                       | 状态            | 性质   |
| -------------------------- | --------------- | ------ |
| link 质量/惯量             | Franka URDF(真) | 🔴 冻结 |
| 关节限位                   | Franka URDF(真) | 🔴 冻结 |
| 臂  armature(转子反射惯量) | 未设(=0)        | 🟠 gap  |
| 臂关节 friction            | 未设(=0)        | 🟠 gap  |

**臂 armature / 关节摩擦未建模(gap)**:真 Franka 关节有大转子惯量 + 干摩擦,sim 里都没搬。但阻抗控制器是**特意**在没有 armature 的情况下调稳的(把阻尼移进隐式 drive,见控制器 docstring)。

## **具体任务层**

### **Cabinet Pour**

机械臂的半径带范围

| 半径带                | 质量                                    | 依据   |
| --------------------- | --------------------------------------- | ------ |
| r ≤ 0.70 m            | 优:g≥0.77,0.15m/s  下预测滞后 ≤21mm     | 剖面 P |
| 0.70–0.775 m          | 可用:g 0.77→0.46,滞后  21→51mm,开始变陡 | 剖面 P |
| ~0.79–0.80  m(瓶方向) | 可达悬崖:残差从  0 跳到 5mm 后 1:1 增长 | 剖面 P |
| ≥ 0.80 m              | 界外平台区                              | E7     |

## **碰撞形状** **`PhysxCollisionShape`****(手层 & 物体层,per-shape)**

| 参数                             | 含义                                               | 标签                  |
| -------------------------------- | -------------------------------------------------- | --------------------- |
| physical_material                | 该形状用哪个材质                                   | 🔴                     |
| contact_offset  / rest_offset    | per-shape  覆盖上面的场景默认                      | 🟠                     |
| patch_radius  / min_patch_radius | 摩擦接触斑半径(影响力矩臂/抗扭)                    | 🟠 接触,影响握持抗滑转 |
| density                          | 密度(auto 质量时用)                                | 🔴 若用自动质量        |
| collision_groups                 | 4 组位(g0 类型/g1 亲和/g2  忽略/g3 id)= 自碰撞控制 | ⚪ 结构非物理          |

## **刚体** **`PhysxRigidBodyComponent`**(每 link / 每物体)

| 参数                                        | 含义                            | 标签                          |
| ------------------------------------------- | ------------------------------- | ----------------------------- |
| mass                                        | 质量                            | 🔴 真值                        |
| inertia                                     | 主惯量                          | 🔴 真值                        |
| cmass_local_pose                            | 质心位姿                        | 🔴 真值                        |
| linear_damping  / angular_damping           | 平动/转动阻尼(=空气/未建模耗散) | 🟠 默认  0,非零=人工耗散需谨慎 |
| disable_gravity                             | 关重力                          | 🔴 (一般 False)                |
| max_contact_impulse                         | 单接触最大冲量上限              | 🟡 防爆炸,过小会漏力           |
| max_depenetration_velocity                  | 穿透弹出最大速度                | 🟡  防"弹飞"                   |
| max_linear_velocity  / max_angular_velocity | 速度上限                        | 🟡                             |

## **关节** **`PhysxArticulationJoint`****(执行器层:臂 & 手)**

| 参数            | 含义                                 | 标签                                               |
| --------------- | ------------------------------------ | -------------------------------------------------- |
| stiffness  (kp) | 驱动刚度                             | 🔴 真控制律                                         |
| damping  (kd)   | 驱动阻尼                             | 🔴 真控制律                                         |
| force_limit     | 执行器力/力矩上限                    | 🔴 真执行器                                         |
| drive_mode      | force / acceleration                 | 🔴                                                  |
| armature        | 转子反射惯量(减速比²×电机惯量)       | 🔴  真值,齿轮手/臂极重要(缺它指令 kd 会过阻尼 4-5×) |
| friction        | 关节干摩擦(frictionloss,齿轮/腱耗散) | 🔴  真值(顶住反驱,缺它"手指发软")                   |
| max_velocity    | 关节速度上限                         | 🟠                                                  |
| limits          | 关节位置限位                         | 🔴 真机械限位                                       |

`stiffness/damping/force_limit/friction` 由 **ManiSkill 控制器配置**在**每次 reset** 逐关节写入(`set_drive_properties`+`set_friction`);`armature` **不在**控制器里,必须单独 `set_armature`(你们现在的 `apply_joint_physics` 就干这个)。这条在第二部分是分层的关键。

## **特殊约束(按需)**

| 机制                              | 参数                                                         | 用途/标签                         |
| --------------------------------- | ------------------------------------------------------------ | --------------------------------- |
| create_fixed_tendon               | stiffness/damping/rest_length/coefficients/limit             | 欠驱动手耦合关节 🔴                |
| PhysxDriveComponent(6-DOF  drive) | 逐轴  x/y/z/twist/swing/slerp 的 stiffness/damping/force_limit + 限位 | 自由体柔性约束(瓶盖螺纹可用它做)🔴 |
| PhysxGearComponent                | gear_ratio                                                   | 齿轮耦合 🔴                        |
| PhysxDistanceJointComponent       | limit(low/high/stiffness/damping)                            | 距离约束 🔴                        |

## **⛔ 锁死 / SAPIEN 不暴露(过表时要知道够不着)**

| 项                        | 说明                                                         |
| ------------------------- | ------------------------------------------------------------ |
| 摩擦 combine  mode        | 两材质摩擦如何合成为接触对有效摩擦(average/min/multiply/max)——PhysX  有,SAPIEN Python 不暴露,锁死内置默认。→ 你只能调各材质  friction,改不了合成规则;手指垫↔瓶盖的有效摩擦是二者经这条锁死规则算出来的。 |
| restitution  combine mode | 同上,不可调。                                                |
| 每形状 PGS/TGS 切换       | 只能场景级切,不能逐体。                                      |

# **摩擦相关参数表**

这里的核心思路是：从真实接触对的摩擦出发，倒推应该设定的逐物体摩擦系数表。 前提假设：Gripper, Sharpa Hand, Wuji Hand, X Hand 的指垫都是硅胶材质，默认其动/静摩擦系数统一为1.2

PhysX 底层的friction combine mode 支持四种模式（带优先级判定）： Average < Min < Multiply < Max

SAPIEN不暴露 friction combine mode 的接口，默认为 average mode，即一个接触面的摩擦系数为两侧物体的摩擦系数的平均值。

## **第一层:真实接触对 μ(硅胶垫 ↔ X,干燥)——带出处**

| 材质类别                  | 真实 pair μ(取值) | 出处                                                         |
| ------------------------- | ----------------- | ------------------------------------------------------------ |
| 硬塑料(PET/PP/ABS)        | 0.8–1.2  → 1.0    | 硅胶对光滑面 CoF≈1.0(Jehbco  厂商技术文)                     |
| 金属(钢,光滑)             | 静  0.5–1.0 → 0.8 | Eson 硅胶材料商:硅胶↔光滑金属 静  0.5–1.0 / 动 0.4–0.8(⬇从 0.9 修正) |
| 木材                      | 0.7–0.95  → 0.9   | 工程手册:软橡胶↔干木 静  0.95,硬橡胶 0.7(EngineeringToolbox/TeachEngineering 表)(⬇从 1.1 修正) |
| 纸板(从木材类拆出)        | 0.2–0.6  → 0.55   | 橡胶↔纸板  0.2–0.6(工程表)——比我原先归入木类低一半,已单列    |
| 蔬果表皮                  | 0.5–0.8  → 0.6    | 果蔬抓取文献:硅胶↔苹果实测  0.8、夹爪设计参考 0.5(MDPI)      |
| 橡胶/软柄                 | 1.3–1.8  → 1.5    | 经典手册橡胶↔橡胶区间外推(🟡无直接实测)                       |
| 皮革/毛毡(YCB  棒球/网球) | ~0.6(估)          | 🟡 无直接来源,标记待实测                                      |

## **第二层:逐物体成表(μ_obj = 2·μ_真实 − 1.2;垫=1.2)**

| 任务                         | 物体(真实材质)                                          | μ_真实                       | 应设 μ_obj                    | 当前代码值       | 状态                                                 |
| ---------------------------- | ------------------------------------------------------- | ---------------------------- | ----------------------------- | ---------------- | ---------------------------------------------------- |
| bottle_cap_unscrew           | 瓶盖(PP)                                                | 1                            | 0.8                           | 2                | 🚩有效 1.6 vs 目标  1.0,待你已点头的修正              |
|                              | 瓶身(PET)                                               | 1                            | 0.8                           | 1                | 小偏(有效 1.1),顺手对齐                              |
| ball_grasping                | YCB 球(默认 055  棒球=皮革;网球=毛毡;实心球=橡胶)       | ~0.6–1.3 按球                | 皮革  0.0 / 橡胶 1.4          | 未设→兜底 0.3    | 🚩静默兜底                                            |
| grasping(shadow  pick)       | 全 YCB 集:罐头(钢  0.8)/纸盒(纸板 0.55)/塑料复制品(1.0) | 按类                         | 钢  0.4 / 纸板 0.0 / 塑料 0.8 | 未设→兜底 0.3    | 🚩静默兜底                                            |
| laptop_open                  | 笔记本壳(ABS)                                           | 1                            | 0.8                           | 未设→0.3         | 🚩兜底,有效 0.75  欠抓 25%                            |
| keyboard_type  ×2            | 键帽(ABS)                                               | 1                            | 0.8                           | 未设→0.3         | 🚩同上                                                |
| mouse_click                  | 鼠标壳(ABS)                                             | 1                            | 0.8                           | 未设→0.3         | 🚩同上                                                |
| button_press                 | 按钮帽(塑料)                                            | 1                            | 0.8                           | 0.5/0.4          | 偏低(有效 0.85)                                      |
| nut_bolt_threading           | 螺母/螺栓(钢)                                           | 0.8                          | 0.4                           | 4.0/3.0          | 🚩🚩有效  2.6 vs 目标 0.8,超真实 3 倍                  |
| peg_insertion                | 桩(按金属算)/孔盒                                       | 0.8                          | 0.4 / 0.4                     | 3.0/2.0、2.0/1.5 | 🚩🚩同级偏高;且桩↔盒是物-物对,现有效  2.5 vs 真实 ~0.3 |
| rotate_in_hand               | 方块(木/塑)                                             | 0.9–1.0                      | 0.6–0.8                       | 未设→0.3         | 🚩兜底                                                |
| articulated_open_close       | laptop(ABS)/drawer(木)/box(纸板)                        | 1.0/0.9/0.55                 | 0.8/0.6/0.0                   | 按资产 spec      | 需逐资产核                                           |
| (任务大全列出、代码暂无资产) | 黄瓜、剪刀、勺、刀、钥匙、电池、线缆、螺丝刀            | 蔬果 0.6/金属 0.8/橡胶柄 1.5 | 0.0/0.4/1.8                   | —                | 资产进来时按表设                                     |

Sources:

- [Jehbco — Coefficient of Friction of Silicone](https://jehbco.com.au/coefficient-friction-changes/)
- [Eson — What is the coefficient of friction of silicone rubber?](https://www.esonmaterial.com/blog/what-is-the-coefficient-of-friction-of-silicone-rubber-2527454.html)
- [EngineeringToolbox — Friction Coefficients for Common Materials](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html)
- [TeachEngineering — Coefficient of Friction Table (PDF)](https://www.teachengineering.org/content/nyu_/activities/nyu_heavy/nyu_heavy_activity1_coftable.pdf)
- [RoyMech — Coefficient of Friction Tables](https://www.roymech.co.uk/Useful_Tables/Tribology/co_of_frict.htm)
- [MDPI Actuators — Robotic Gripper for Fruit Picking(硅胶↔果实)](https://www.mdpi.com/2076-0825/13/9/338)
- [NIST — Frictional Properties of Rubber](https://nvlpubs.nist.gov/nistpubs/jres/28/jresv28n4p439_a1b.pdf)