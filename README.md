# 2K3000/9A1000 INT8 算力测试

在**龙芯2K3000(LG200)或9A1000(LG210) 平台**运行，推荐采用root用户执行。

程序依赖龙芯自研LACm算力栈、OpenCL库，运行前先通过clinfo 命名探测并确保设备处于健康状态。

## 1. 准备环境

- Linux LoongArch64，Python ≥3.7、g++、系统 `libOpenCL.so.1`。
- 已工作的 9A1000 驱动和匹配的 LACm/OpenCL 运行库；运行用户有 GPU 设备权限。
- 本包已带 OpenCL 开发头文件及其许可证，不包含驱动和厂商运行库。
- 当前验证配套为 LACm 0.1.0，目录应含 `lib/liblsocl64.so.0` 和 `lib/llvm/lib/libLLVM-18rc.so`。

## 2. 运行

```bash
tar -xzf 9a1000-int8.tar.gz
cd 9a1000-int8
sha256sum -c SHA256SUMS

# 把这里改成目标机的实际 LACm 根目录
python3 -u run_int8_mma_peak.py --runtime /opt/lacm-0.1.0
```

也可将运行库放在本目录 `runtime/`。

省略 `--runtime` 时会查找该目录、`/opt/lacm-*` 和既有用户目录布局；找到多个版本时必须显式指定。

仅检查原生编译、不执行 GPU 程序：

```bash
python3 -u run_int8_mma_peak.py --runtime /opt/lacm-0.1.0 --build-only
```

正式测试前确保 GPU 空闲状态，包括暂停占用同卡的推理业务。

> [!note]
>
> 若遇到python脚本编译失败，也可采用下面的方式先编译CPP文件：
>
> g++ int8_mma_peak.cpp -o int8_mma_peak -L /opt/lacm/lib/ -lOpenCL -I /opt/lacm-0.1.0/include

脚本不停止服务、不改驱动、不锁频。

测试结果示例：

```bash
# python3 -u run_int8_mma_peak.py --runtime /opt/lacm-0.1.0
==============================================================================
2K3000 INT8 MMA COMPUTE TEST
==============================================================================
PCI device     : 0014:9a10
Data type      : INT8 (INT32 accumulation)
Trials         : 3
Kernel iters   : 5
MMA repeats    : 65536 per launch, 16 chains
Timer          : GPU events (seconds = total per trial)
------------------------------------------------------------------------------
trial     seconds    best kernel                TOPS
------------------------------------------------------------------------------
1           3.624    mma8x8x16                 6.068
2           3.624    mma8x8x16                 6.068
3           3.624    mma8x8x16                 6.068
------------------------------------------------------------------------------
Device         : 2K3000 (LG200)
Compute units  : 2
Clock          : 0.800 GHz (reported)
Average        : 6.068 TOPS
==============================================================================
Evidence       : ${PWD}/2K3000-int8/results/mma-20261231T021652.028213Z

```

## 3. 看结果

终端显示三轮 `trial / seconds / best kernel / TOPS` 和最终 `Average`。默认结果在 `results/mma-<UTC时间戳>/`，回传整个结果目录即可：

| 文件 | 用途 |
|---|---|
| `summary.json` | 节点名、三轮数据、均值、文件哈希、是否完成 |
| `measurement.log` | GPU 原始计时与前后数值校验 |
| `build.log` | 编译诊断 |

成功须进程退出码为 0、`measurement_completed=true`，且原始日志中前后两次校验均 PASS。

`--build-only` 不产生算力成绩，`measurement_completed` 保持 false。可用 `--out ./results/board-a-01` 指定一个尚不存在的结果目录。

## 测量口径

这是原生 **8×8×16 INT8 MMA／INT32 累加**的寄存器驻留密集指令吞吐测试，内核名为 `mma8x8x16`，不是 clpeak 的 char 向量测试，也不代表完整 GEMM 或模型推理速度。

- 256 工作组，每组 256 work-item，32-lane 子组，16 条独立累加链，65,536 次循环。
- 三轮、每轮五次 kernel launch；`seconds` 为该轮五次 launch 的 GPU event 总耗时。
- 计时前、后各校验全部 2,097,152 个 INT32 输出。
- 每 launch 运算数：`256 × (256/32) × 16 × 65536 × (2×8×8×16) = 4,398,046,511,104`。
- `TOPS = 运算数 / 单次 launch 秒数 / 10^12`。乘、加各计一次；不再乘 32。

历史同环境9A1000三轮平均约 **28.250797 TOPS@999MHz**，仅供判断量级，也不是合格阈值。

计时、运算量、全量校验和 C++/OpenCL 内核沿用已验证版本；包装脚本仅增加路径参数、独立结果目录和仅编译模式。

常见问题：

- `Build failed` 查看 build.log；
- 平台或库加载失败先核对驱动/运行库/loader；
- `Wrong device` 表示当前 OpenCL 名称不等于已验证的 `LG210`，应先核对平台与设备枚举，不要为出分跳过检查。
