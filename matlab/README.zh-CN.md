# ADCToolbox（MATLAB）

[English Documentation](README.md) | [仓库总览](../README.md) | [更新日志](../CHANGELOG.md)

ADCToolbox 的 MATLAB 实现，涵盖 ADC 频谱分析、时域误差诊断、数字位权重校准、过采样与 CDAC 权重分析。

**环境要求：** MATLAB R2020a 及以上。核心分析函数仅依赖基础 MATLAB（内置 `'hann'`/`'rect'` 窗）；自定义窗函数句柄需 Signal Processing Toolbox，`ntfperf` 需 Control System Toolbox。

## 快速上手

```matlab
% 首次运行时将 matlab/src 加入 MATLAB 路径
run('setupLib.m');

% 1. 单音 FFT 频谱分析
[enob, sndr, sfdr, snr, thd] = plotspec(sig, Fs);

% 2. 前景位权重校准与余量/溢出诊断
[weight, offset, postcal] = wcalsin(bits, 'order', 5);
plotwgt(weight);
bitchk(bits, weight);
```

在 MATLAB 中执行 `help <函数名>` 可直接查看各函数的完整语法、参数与示例。

## 函数速查表

### 频谱与信号基础
| 函数 | 用途 |
|---|---|
| `plotspec` | FFT 频谱图及 ENOB / SNDR / SFDR / SNR / THD / NSD 指标计算 |
| `plotphase` | 极坐标谐波相位谱 |
| `sinfit` | 四参数最小二乘正弦拟合（`freq`、`mag`、`dc`、`phi`） |
| `findfreq` | 归一化基波频率自动估计 |
| `findbin` | 相干采样 bin 计算 |
| `alias` | 奈奎斯特区混叠频率计算 |

### 误差分析与线性度
| 函数 | 用途 |
|---|---|
| `tomdec` | Thompson 谐波与非谐波残差分解 |
| `errsin` | 按相位或幅值统计正弦误差直方图（AM/PM/噪声诊断） |
| `inlsin` | 正弦直方图 DNL / INL 计算 |
| `adcpanel` | AOUT / DOUT 多面板综合诊断看板 |
| `shortcut/errsinv` | `errsin(..., 'xaxis', 'value')` 快捷入口 |

### 数字校准与位级诊断
| 函数 | 用途 |
|---|---|
| `wcalsin` | 正弦前景位权重校准 |
| `wcalrescale` | 将校准权重缩放到标称/目标量纲 |
| `cdacwgt` | 分段桥接 CDAC 解析位权重与总电容计算 |
| `plotwgt` | 位权重 radix 可视化与有效分辨率评估 |
| `bitchk` | 亚二进制余量分布与跨位溢出溯源检查（`chkpos`） |
| `plotres` | 部分和位对残差散点图 |
| `shortcut/plotressin` | 自动调用 `wcalsin` 并将校准权重送入 `plotres` |
| `bitact` | 各位 0/1 翻转活跃度检查 |
| `bitsweep` | MSB 到 LSB 逐位累加 ENOB 扫描 |

### 过采样与噪声整形
| 函数 | 用途 |
|---|---|
| `ntfperf` | Delta-Sigma NTF 带内理论噪声抑制增益 |
| `perfosr` | 实测 SNDR / SFDR / ENOB 随 OSR 变化扫描 |
| `ifilter` | 理想 FFT 砖墙带通滤波器 |
| `noiseshape` | 行为级噪声整形量化器辅助函数 |

## 目录结构

- `src/` — 活跃 MATLAB 核心函数（`src/shortcut/` 为快捷封装）。
- `data_generation/` — 正弦波、SAR、Pipeline 合成测试数据生成脚本。
- `tests/` — 验证测试套（`common`、`aout`、`dout`、`oversampling`）；仅用于历史基准回归的旧脚本隔离在 `tests/legacy_ref/` 中（不会被 `setupLib.m` 暴露到用户路径）。

## 运行测试

在仓库根目录执行（参数与退出码说明见 [MATLAB_TESTS_OVERVIEW.md](MATLAB_TESTS_OVERVIEW.md)）：

```bash
python matlab/tests/run_matlab_tests.py all
```

或在 MATLAB 中直接运行：

```matlab
cd matlab/tests
run_all
```
