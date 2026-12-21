# TireTire 物理模型、方程体系与准确性核验说明

[返回使用指南](README.md) · [PDF 完整手册](docs/TireTire_Physical_Model_and_Verification.pdf) · [自动核验脚本](cord_debond/verify.py) · [文献对照数据](cord_debond/benchmarks.py)

本说明用统一符号与单位制（`mm`、`N`、`MPa`、`N/mm = mJ/mm²`、`°C`）梳理仓库内的全部物理模型，明确每一套模型的控制方程、边界条件、适用范围，以及**如何独立核验其准确性**。

---

## 1. 一图看懂全部模块（避免概念混淆）

仓库按物理问题拆成四个独立层次，互不混用：

1. **单帘线分层抽出 (`cord_debond/layered.py`)** — 单调横梁位移控制、分段精确解析解；含可选黏合胶层、试验机/外露段串联柔度 (`TestRig`)、以及可选 Lamé 径向耦合。
2. **单帘线经典抽出 (`cord_debond/pullout.py` + `cohesive.py`)** — 有限差分/有限元离散；支持 Alfano–Sacco 滞回库仑摩擦往返加载、扩展中摩擦尾流的有柔度卸载/再加载闭式解、服务柔度折返后的双路径（加载端局部回弹 + Griffith 等功前沿）以及防负位移的刚性/软橡胶 Crisfield 弧长法。
3. **径向耦合与胶料标定 (`cord_debond/radial.py` + `environment.py`)** — 轴对称 Lamé 厚壁圆筒计算泊松收缩与热失配附加界面压力，并将非恒定法向压耦合进 Gao–Mai–Cotterell 指数滑移解；提供 `calibrate_compound` 从实测曲线标定真实胶料参数。
4. **整胎断面与带束层端部脱层 (`cord_debond/tire_structure.py`)** — 独立于单帘线抽出的整胎结构模型：Day–Gehman 真空胎轴对称薄膜平衡 + Puppo–Evensen/Ebbott $\pm\theta$ 交叉带束层间周向剪切脱层。

---

## 2. 符号与单位速查表

| 符号 | 含义 | 单位 |
| --- | --- | --- |
| $r, R, L, t$ | 帘线包络半径、夹持外半径、埋入长度、黏合胶层厚度 | mm |
| $P = 2\pi r,\; EA$ | 帘线传力周长、钢帘线有效轴向刚度 | mm, N |
| $G_m, G_a, k$ | 主体橡胶剪切模量、胶层剪切模量、界面切向刚度 | MPa, MPa, MPa/mm |
| $C = C_a + C_m,\; K = (C + 1/k)^{-1}$ | Chen–Yan 串联剪切柔度、等效界面切向刚度 | mm/MPa, MPa/mm |
| $T_0, G_{II}, h = \mu p$ | 界面内聚强度、纯内聚断裂能、库仑残余剪应力 | MPa, N/mm, MPa |
| $u, \delta, D$ | 帘线轴向位移、界面滑移、试验机横梁位移 | mm |
| $K_r, \omega_p, \lambda$ | 径向组合刚度、泊松压降系数 ($-\omega_p N$)、GMC 衰减系数 $P\mu\omega_p$ | MPa, MPa/N, mm⁻¹ |
| $p_i, N_\phi, N_\theta$ | 轮胎充气内压、胎体经向合力、带束周向张力合力 | MPa, N/mm, N/mm |
| $W, h_s, G_s, A_{11}, A_{66}, A_{16}$ | 带束半宽、层间胶厚、层间胶剪切模量、单层带束面内刚度分量 | mm, mm, MPa, N/mm |

---

## 3. 单根帘线抽出模型

[单帘线补充说明](PHYSICS.md) 给出 H 形试样、接触长度缩短、极限拉力截断、起裂前松弛与反演的方程和试验边界。[四页算例](results/physics/TireTire-0.4.0.pdf) 采用给定恒压，适合与下述径向耦合对照。

### 3.1 环形剪切柔度与基本剪滞方程

采用 [Chen 与 Yan (2015)](https://users.monash.edu/~wyan/papers-pdf/2015/Zuorong-shear-lag-model-mechanics-of-materials-2015.pdf) 的轴对称环形剪滞假设，各半径单位轴长剪力相同，逐层积分得到

$$
C_a = \frac{r}{G_a}\ln\frac{r+t}{r},\qquad
C_m = \frac{r}{G_m}\ln\frac{R}{r+t},\qquad
u = \delta + (C_a + C_m)\tau,
$$

轴向平衡满足 $EA\,u'' = P\tau$，自由端 $u'(0) = 0$，抽出端 $u(L) = U$、$F = EA\,u'(L)$。

### 3.2 两种界面本构与分层解析传递

- **分层求解器 (`LayeredPullout`)**：单调双线性内聚 + 随软化进度 $s=(\delta-\delta_0)/(\delta_f-\delta_0)$ 线性动员的摩擦 $\tau = (1-s)T_0 + s h$。沿完好 $[0,a]$（$\cosh$）、软化 $[a,b]$（$\sin/\cos$）、滑移 $[b,L]$（二次或 GMC 指数）分段精确传递；耦合试验机外露段 $L_g$ 与机架柔度 $C_f$ 时，$C_e = L_g/EA_g + C_f/1000$、$D = u(L) + C_e F$，按 $dD/d\xi = 0$ 直接定位横梁位移失稳折点并校核突跳功差 $W_{\text{before}} - W_{\text{after}} \ge 0$。
- **经典求解器 (`CordPullout` + `BilinearShearCohesive`)**：遵循 Alfano–Sacco (2006) 与 `diffcohesive` 的损伤–摩擦本构，损伤比例 $d = \frac{\delta_f(\delta-\delta_0)}{(\delta_f-\delta_0)\delta}$，未损部分保持弹性刚度 $k$，已损部分携带记忆非弹性滑移的库仑回映（$\pm\mu p$ 之间以刚度 $k$ 粘着卸载/再加载）。

### 3.3 有橡胶柔度时扩展中摩擦尾流的卸载与再加载闭式解

当稳态前沿 $z_f = L - d$ 位于埋入段内、已发生正向滑移后释放抽出端至 $u_{\text{end}} \le u_{\text{loaded}}$：在 Alfano–Sacco 卸载规则下，**完好区、部分损伤软化区以及粘着尾流区的增量切线刚度均为 $k$**，因此整个未反向滑移区间 $[0, z_r]$ 共享统一串联柔度 $1 + c k$ 与传递常数 $\beta = \sqrt{PK/EA}$，精确满足

$$
EA\,\Delta u''(z) = P K\,\Delta u(z),\qquad \Delta u'(0)=0 \implies
\Delta\delta(z) = A\cosh(\beta z).
$$

- **纯粘着卸载**（$|u_{\text{end}} - u_{\text{loaded}}| \le (1 + ck)\frac{2\mu p}{k}$）：全长粘着，$A = \frac{u_{\text{end}} - u_{\text{loaded}}}{(1+ck)\cosh(\beta L)}$。
- **局部反向滑移**（超出粘着窗口）：加载端侧 $[z_r, L]$ 切至 $-\mu p$，$\Delta u'' = -4\kappa$（$\kappa = \pi r\mu p / EA$），粘着区 $[0, z_r]$ 在 $z_r$ 处达到 $-\frac{2\mu p}{k}$ 并与反向段保持 $u, u'$ 连续。由此得到橡胶柔度导致的前沿力变化 $\Delta F(z_f) = EA\,\Delta u'(z_f)$。
- **再加载 (`reload_wake_slip`)**：窗口内叠加 $(u_{\text{rel}}/(1+ck))\cosh(\beta z)/\cosh(\beta L)$；若反向区已打开且再加载超过粘着窗口，则对称出现正向再滑移前沿 $z_{f2} \ge z_r$。在 $c=0.004\text{ mm/MPa}$ 下与有限元全量求解最大偏差 $< 3\times 10^{-5}\text{ mm}$。

### 3.4 服务柔度折返后的平衡路径与位移控制突跳核对

在服务几何（$r=0.3\text{ mm}, R=1.0\text{ mm}, G_m=2\text{ MPa}$）下，$c \approx 0.1806\text{ mm/MPa}$，使 $c \cdot T_0 / (\delta_f - \delta_0) \approx 26.5 > 1$。因为 $EA\,u'' = P\tau \ge 0$ 要求 $u(z)$ 沿 $z$ 单调不减，而软化段 $du/d\delta < 0$，**连续平滑的软化区在折返后不存在**。仓库提供两条均可独立验证的折返后平衡构造，并与位移控制突跳严格对应：

1. **加载端局部软化回弹闭式场 (`folded_softening_slip`)**：加载端滑移 $\delta_L \in [\delta_0, \delta_f]$ 持续增大，$u_L = \delta_L + c\tau(\delta_L)$ 折返下降，埋入内部 $z < L$ 保持弹性卸载 $u(z) = u_L \cosh(\beta z)/\cosh(\beta L)$。软橡胶弧长法 (`solve_arc_length`) 与界面滑移控制 (`solve_interface_slip`) 均收敛到此解（误差 $<10^{-9}\text{ mm}$）。
2. **连续体 Maxwell/Griffith 等功扩展前沿 (`folded_equilibrium_curve`)**：界面在锐前沿 $z = a$ 以等前向功条件 $\frac{1}{2}K u_*^2 = G_{\text{sep}} + h(u_* - \delta_f - c h) + \frac{1}{2} c h^2$ 从完好直接跃迁至滑移（无摩擦时前沿力精确退化为稳态扩展力 $\sqrt{4\pi r EA G_{II}}\tanh(\beta a)$），整条路径外功 $\int F\,du$ 与内功 $W$ 相对差 $<10^{-6}$。
3. **位移控制突跳审计 (`snap_through_audit`)**：证明对默认服务几何，$u_{\max}^{\text{Griffith}} \approx 0.54\text{ mm} < u_{\text{limit}} \approx 2.17\text{ mm}$（8 MPa 时 $1.18 < 2.39\text{ mm}$），即在位移控制失稳点不存在部分脱粘的等功平衡态，故只能突跳至整段滑移解 `fully_slid_slip`，且总功释放 $\Delta W = W_{\text{before}} - W_{\text{after}} > 0$（0 MPa 约 1358 mJ，8 MPa 约 911 mJ）。

### 3.5 弧长法的折点跨越与防负位移保护

- **热湿有压工况离开抽出分支的原因（Issue #11）**：当软化区抵达自由端进入回弹段时，摩擦尾流节点卸载并触及反向库仑极限 $-\mu p$；浮点舍入使 `coulomb` 严格不等式将部分滑移节点误判为粘着刚度 $+k$，阻断载荷端切线向软化区传递，导致预测方向翻转至全长纯弹性卸载分支（脱粘长度冻结并一路退到负位移与负力）。修复后采用方向微扰切线 $\delta + \epsilon\,\Delta\delta_{\text{prev}}$、拒绝零损伤推进/负位移/受压步并回滚非弹性记忆，彻底消除负位移。
- **软橡胶起裂折点跨越（Issue #7）**：当 $u(\delta)$ 折返时，求解器先精确定位局部极限滑移 $\delta_{\text{limit}}$，再沿加载端微开、内部微卸载的方向切线选定使 $\Delta\delta_L > 0$ 的分支，顺利越过折点并追踪完整软化回弹；经典页同步开放「橡胶弧长」，并明确标记每条弧长路径的完成状态。

---

## 4. Lamé 径向耦合（泊松收缩 + 热失配）与胶料标定

### 4.1 轴对称厚壁圆筒径向压力公式 (`cord_debond/radial.py`)

对半径 $r$ 的钢帘线与外半径 $R$ 的橡胶环，在平面应力（抽出试块端面自由 $\sigma_{zz}=0$，默认）或平面应变（$\varepsilon_{zz}=0$）下，橡胶环径向刚度 $K_{r,\text{mat}}$ 与钢帘线径向柔度 $C_{\text{cord}}$ 串联得组合径向刚度 $K_r = (1/K_{r,\text{mat}} + C_{\text{cord}})^{-1}$：

- **外壁夹持 ($u_r(R)=0, \sigma_{zz}=0$)**：$K_{r,\text{mat}} = \frac{2 G_m [(1+\nu_m)r^2 + (1-\nu_m)R^2]}{(1-\nu_m)(R^2-r^2)}$；升温时受限橡胶向内挤压帘线，$\Delta p_{\text{thermal}} > 0$。
- **外壁自由 ($\sigma_{rr}(R)=0, \sigma_{zz}=0$)**：$K_{r,\text{mat}} = \frac{2 G_m (1+\nu_m)(R^2-r^2)}{(1-\nu_m)r^2 + (1+\nu_m)R^2}$；低于硫化参考温度冷却时橡胶收缩抱紧帘线 ($\Delta p_{\text{thermal}} > 0$)，高于参考温度加热时放松 ($\Delta p_{\text{thermal}} < 0$)。
- **泊松收缩压降**：钢帘线受轴力 $N(z)$ 径向收缩 $-\nu_s N / (EA)$，给出 $\Delta p_{\text{Poisson}}(N) = -\omega_p N$，其中 $\omega_p = K_r \nu_s / EA$。

在默认几何（$r=0.3\text{ mm}, R=1.0\text{ mm}, G_m=2.0\text{ MPa}, \nu_m=0.49$）下核对量级：
- $F = 362\text{ N}$ 时泊松压降为 `-0.0068 MPa`（外壁自由）/ `-0.0107 MPa`（外壁夹持）；$F = 1325\text{ N}$ 时为 `-0.025 ~ -0.039 MPa`。
- $25 \to 100^\circ\text{C}$ 热失配压力为 `-0.021 MPa`（外壁自由）或 `+0.077 MPa`（外壁夹持）。

启用径向耦合后，滑移区剪应力变为 $\tau(z) = \mu\max(0, p_{\text{base}} - \omega_p N(z))$，分层求解器直接积分 exact **Gao–Mai–Cotterell (1988) 指数解** $N(z) = N_{\text{sat}} - (N_{\text{sat}} - N_b)e^{-\lambda(z-b)}$（$\lambda = P\mu\omega_p$），经典有限元求解器在三对角矩阵中同步耦合该项，两者尾力误差 $< 10^{-11}$。

### 4.2 真实胶料四步标定流程 (`calibrate_compound`)

1. **裸帘线与机架**：多标距拉伸斜率 $\to$ `TestRig.from_gauge_tests` 分离 $EA_g$ 与 $C_f$。
2. **主体胶模量**：独立单剪/双剪试验测定 $G_m(T)$。
3. **基准断裂能与摩擦系数**：无压多埋长峰值反求 $G_{II}$；已知法向压力下的完全滑移尾力拟合 $\mu = F_{\text{slide}}/(2\pi r L p)$。
4. **温湿度敏感系数与留出验证**：由不同温度峰值反演断裂能温敏系数 `energy_per_c`（不改变独立的内聚强度温敏系数 `strength_per_c`；如具备独立强度–温度数据可通过 `temperature_strengths` 单独标定），由湿度峰值反演 `humidity_retention`，并**保留独立埋长与温度试样作为留出验证集**，禁止用留出点调参。

---

## 5. 真空胎整胎断面与带束层端部周向剪切脱层

该模块位于 [cord_debond/tire_structure.py](cord_debond/tire_structure.py)，拥有独立的控制方程与边界条件：

### 5.1 真空胎轴对称断面膜平衡 (`TubelessTireSection`)

- **胎侧（无环向刚度径向胎体膜）**：
  $$r\,N_\phi(r) = C_\phi = \text{const},\qquad r\,N_\phi\sin\psi(r) = \frac{p_i}{2}\big(r^2 - r_m^2\big),$$
  在胎肩处与胎冠横向圆弧满足 $C^1$ 切线连续 $\sin\psi_s = \sqrt{1-(W_b/R_t)^2}$，由此直接给出单根胎体帘线张力 $T_{\text{cord}} = C_\phi / (r_c n_c)$。
- **胎冠带束区（充气 + 离心平衡）**：
  $$\frac{N_\theta}{r_c} + \frac{N_\phi(r_c)}{R_t} = p_i + \rho_A \frac{v^2}{r_c},$$
  两层等张力带束层间的胎冠径向均衡法向压力为 $p_{12} = \frac{1}{2}\big(p_i - N_\phi(r_c)/R_t\big)$。该轴对称薄膜平衡仅受充气内压 $p_i$ 与行驶速度 $v$ 驱动；输入项 `vertical_load_kn` 仅用于估算接地印痕面积 $A_{\text{fp}} = F_z / (1.1 p_i)$ 以作量级参照，不进入轴对称断面合力 $N_\phi, N_\theta$。

### 5.2 $\pm\theta$ 交叉带束层端部周向剪切脱层 (`BeltEdgeDelamination`)

两层交叉钢丝带束层（$+\theta / -\theta$）通过厚度 $h_s$、剪切模量 $G_s$ 的层间胶粘结。由经典层合板理论求单层刚度 $A_{11}, A_{66}, \pm A_{16}$。在周向应变 $\varepsilon_x$ 下，两层产生反对称周向相对滑移 $u_1 = +u(y), u_2 = -u(y)$：

- **控制方程与边界条件**（完好区 $y \in [0, W - a_d]$）：
  $$A_{66}\,u''(y) - \frac{2G_s}{h_s}u(y) = 0,\qquad u(0) = 0,\qquad N_{xy}^{(1)}(W) = A_{16}\varepsilon_x + A_{66}u'(W) = 0.$$
- **脱层区有界库仑粘滑平衡**（$y \in (W - a_d, W]$，裂面摩擦限 $\tau_f = \mu p_n$）：
  - 当 $|A_{16}\varepsilon_x| > \tau_f a_d$ 时，整个脱层段滑移，$\tau_{xz} = -\operatorname{sign}(A_{16}\varepsilon_x)\tau_f$、$N_{xy}(y) = \operatorname{sign}(A_{16}\varepsilon_x)\tau_f(W-y)$，有效驱动 $S_{\text{eff}} = |A_{16}\varepsilon_x| - \tau_f a_d$。
  - 当 $|A_{16}\varepsilon_x| \le \tau_f a_d$ 时，裂尖被摩擦完全屏蔽（$S_{\text{eff}} = 0$），在 $[0, y_{\text{stick}}]$ 上粘着静止（$u=0, \tau_{xz}=0, N_{xy}=A_{16}\varepsilon_x$），而自由边滑移带 $(y_{\text{stick}}, W]$（长度 $L_{\text{slip}} = |A_{16}\varepsilon_x|/\tau_f \le a_d$）以饱和摩擦 $\tau_{xz} = -\operatorname{sign}(A_{16}\varepsilon_x)\tau_f$ 滑移，使 $N_{xy}$ 在裂尖与粘滑分界均连续且精确满足 $N_{xy}(W)=0$。
- **裂尖层间剪应力与能量释放率**：
  $$\tau_{\text{tip}} = \alpha S_{\text{eff}}\tanh\!\big(\alpha(W-a_d)\big),\qquad
  G(a_d) = \frac{h_s}{2G_s}\tau_{\text{tip}}^2 = \frac{S_{\text{eff}}^2}{A_{66}}\tanh^2\!\big(\alpha(W-a_d)\big),$$
  其中 $\alpha = \sqrt{2G_s/(h_s A_{66})}$。无摩擦时该式与势能差分 $-\partial\Pi/\partial a_d$ 严格一致（相对差 $<10^{-9}$），并与独立一维有限元位移解吻合（相对误差 $<4\times 10^{-5}$）。

---

## 6. 三层准确性核验体系与公开文献对照

运行 `python -m cord_debond.verify` 可一键复现全部三层核验（共 13 项）：

1. **Tier 1 · 数学、守恒与独立求解器核对（9 项）**：检验每一个核心物理模块的方程实现与守恒律，相对误差均在 $10^{-12}\sim 10^{-5}$ 量级。
2. **Tier 2 · 独立网格收敛核对（1 项）**：在默认分层试样上独立组装 41 / 81 / 161 节点非线性弹簧有限元，覆盖峰值两侧与局部滑移，最大反力偏差依次为 `0.422 → 0.109 → 0.0255 N`。
3. **Tier 3 · 公开文献留出对照（3 项，`python -m cord_debond.benchmarks`）**：
   - **Jiang 等 (2022) 全钢子午胎水热浸泡（图 11，CC BY 4.0）**：26 个读图点中 11 个留出点表观剪切强度 MAE `0.270 MPa`、RMSE `0.347 MPa`、MAPE `6.15%`（仅检验同一浸泡序列已知日期之间的能量插值，90 °C 组直接强度插值更准，不可外推未知胶料寿命）。
   - **Li 等 (2019) ST630 钢丝绳输送带（表 1）**：仅用 50 mm 标定等效 $G_{II} = 39.65\text{ N/mm}$，外推 70 / 80 / 100 mm 三个留出埋长，MAPE `3.85%`、MAE `230 N`（按长度正比外推为 `329 N`）。仅验证埋长非线性趋势。
   - **Fujita 等 (2013) 多股裸帘线拉伸（图 8、9，试样 A）**：9 点拟合、7 点留出，单段 / 两段 / 三段刚度拉力 MAE 分别为 `64.11` / `10.13` / `3.01 N`（第一转折约 `2.97%` 与表 2 初伸长 `3.0%` 接近；因缺卸载曲线，抽出内核仅取已拉直段弹性切线刚度）。

另可运行 `python -m cord_debond.validation --samples 6500`，检查单调抽出的行程、峰值、反求和退出条件。附加 `--radial` 时交替使用夹持与自由外壁。两组扫描独立于上面 13 项核验，详见[对照数据与方法](PHYSICS.md)。

## 7. 已知边界与不适用情形

- 单帘线主模型采用**准静态一维剪滞**，默认固定接触长度。有限抽出只在整段脱粘后缩短名义接触长度。保持试验单独计算完好阶段的橡胶黏弹性。两者均未模拟三维大变形、损伤与松弛耦合、疲劳扩展、腐蚀动力学或股间滑移。
- 整胎断面模型采用**轴对称薄膜平衡**，不含胎体弯曲刚度、非轴对称接地三维变形与动态驻波；带束层端部脱层采用**层间剪切主控二维剪滞模型**，未含三维自由边剥离正应力 $\sigma_{zz}$ 与裂纹偏折进入胎肩胶块的混合模式路径。
- 首页预设的界面参数和温湿度系数用于**机理演示与敏感性比较**，用于具体轮胎配方预测前，须按第 4.2 节流程完成该胶料的独立标定与留出验证。
