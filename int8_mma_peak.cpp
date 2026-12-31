// ============================================================================
//  int8_mma_peak.cpp
//  9A1000（设备名 LG210）原生 INT8 MMA 指令吞吐基准测试 —— 主机端程序
//
//  流程：
//    1. 解析命令行参数并做范围检查；
//    2. 枚举 OpenCL 平台与 GPU 设备，确认设备名为 LG210；
//    3. 读取同目录下的 int8_mma_peak.cl 源码并编译；
//    4. 运行 subgroup_info 内核，确认子组（subgroup）宽度为 32；
//    5. 运行 mma_int8 内核，用 OpenCL 事件计时并折算 TOPS；
//    6. 计时前、计时后各做一次输出全量校验。
//
//  命令行参数：
//    argv[1] iterations : 内核内 MMA 循环次数，默认 65536，范围 1..65536
//    argv[2] groups     : 工作组数量，      默认 256，  范围 1..2048
//    argv[3] launches   : 每轮 trial 的 launch 次数，默认 5，范围 1..30
//
//  编译依赖：deps/include 下的 OpenCL 头文件、系统 libOpenCL.so.1。
//  运行依赖：同目录下的 int8_mma_peak.cl、LACm 运行库（由 Python 启动脚本配置）。
//
//  退出码：
//    0 成功          2 命令行参数越界       3 设备名不是 LG210
//    4 内核源码为空  5 子组宽度不是 32      6 数值校验失败
//    7 事件计时异常  1 OpenCL API 调用失败（见 stderr）
// ============================================================================

#define CL_TARGET_OPENCL_VERSION 120

#include <CL/cl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

// 统一的 OpenCL 错误检查：失败时打印“调用名 + 错误码”并直接退出进程。
void ck(cl_int status, const char* call)
{
    if (status != CL_SUCCESS) {
        std::cerr << call << " error=" << status << std::endl;
        std::exit(1);
    }
}

// 读取设备的字符串型属性（如 CL_DEVICE_NAME）。
// 先问所需长度，再分配缓冲区读取，最后去掉补齐用的末尾 '\0'。
std::string info(cl_device_id d, cl_device_info key)
{
    size_t n = 0;
    ck(clGetDeviceInfo(d, key, 0, nullptr, &n), "info size");

    std::string s(n, '\0');
    ck(clGetDeviceInfo(d, key, n, &s[0], nullptr), "info");

    while (!s.empty() && !s.back()) {
        s.pop_back();
    }
    return s;
}

}  // namespace

int main(int argc, char** argv)
{
    // ------------------------------------------------------------------
    // 1. 解析命令行参数并检查取值范围
    // ------------------------------------------------------------------
    const unsigned iterations = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 65536;
    const size_t   groups     = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 256;
    const unsigned launches   = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 5;

    if (!iterations || iterations > 65536 || !groups || groups > 2048 || !launches || launches > 30) {
        return 2;
    }

    // 每个工作组固定 256 个 work-item；全局 work-item 数 = 工作组数 × 256。
    const size_t local = 256;
    const size_t global = local * groups;

    // ------------------------------------------------------------------
    // 2. 选择平台和设备，并确认是我们验证过的 LG210
    // ------------------------------------------------------------------
    cl_platform_id platform;
    cl_device_id   device;
    cl_uint        count = 0;
    cl_int         status = 0;

    ck(clGetPlatformIDs(1, &platform, &count), "platform");
    ck(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, &count), "GPU");

    // 设备名不符时直接退出，避免在未知硬件上测出没有意义的成绩。
    if (info(device, CL_DEVICE_NAME) != "LG210") {
        std::cerr << "Wrong device" << std::endl;
        return 3;
    }

    // 读取计算单元数与标称时钟频率，仅用于输出设备信息。
    cl_uint compute_units = 0, clock_mhz = 0;
    ck(clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units), &compute_units, nullptr), "compute units");
    ck(clGetDeviceInfo(device, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(clock_mhz), &clock_mhz, nullptr), "clock frequency");

    std::cout << "device_name=" << info(device, CL_DEVICE_NAME)
              << " compute_units=" << compute_units
              << " clock_mhz=" << clock_mhz << std::endl;

    // ------------------------------------------------------------------
    // 3. 创建上下文、带性能分析的命令队列
    // ------------------------------------------------------------------
    cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
    ck(status, "context");

    // CL_QUEUE_PROFILING_ENABLE 是后面用事件拿 GPU 计时的前提。
    cl_command_queue queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &status);
    ck(status, "queue");

    // ------------------------------------------------------------------
    // 4. 读取并编译 OpenCL 内核源码
    // ------------------------------------------------------------------
    std::ifstream stream("int8_mma_peak.cl");
    std::string source((std::istreambuf_iterator<char>(stream)), {});
    const char* text = source.c_str();
    if (source.empty()) {
        return 4;
    }

    cl_program program = clCreateProgramWithSource(context, 1, &text, nullptr, &status);
    ck(status, "program");

    // 该内核用了子组与向量 MMA 扩展，按 OpenCL C 2.0 编译。
    status = clBuildProgram(program, 1, &device, "-cl-std=CL2.0", nullptr, nullptr);
    if (status) {
        // 编译失败时把完整构建日志打到 stderr，便于定位问题。
        size_t n = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, '\0');
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
        std::cerr << log << std::endl;
        ck(status, "build");
    }

    // ------------------------------------------------------------------
    // 5. 分配输出缓冲区：每个 work-item 输出 32 个 int32
    //    （16 条累加链 × 每条链 2 个 lane）
    // ------------------------------------------------------------------
    std::vector<int32_t> output(global * 32);

    cl_mem buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, output.size() * sizeof(int32_t), nullptr, &status);
    ck(status, "buffer");

    // ------------------------------------------------------------------
    // 6. 前置检查：运行 subgroup_info，确认子组宽度确实是 32
    // ------------------------------------------------------------------
    cl_kernel subgroup = clCreateKernel(program, "subgroup_info", &status);
    ck(status, "subgroup kernel");

    ck(clSetKernelArg(subgroup, 0, sizeof(buffer), &buffer), "subgroup arg");
    ck(clEnqueueNDRangeKernel(queue, subgroup, 1, nullptr, &global, &local, 0, nullptr, nullptr), "subgroup launch");
    ck(clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, global * sizeof(int32_t), output.data(), 0, nullptr, nullptr), "subgroup read");

    // 本测试依赖 32-lane 子组语义；任何一项不等于 32 即视为环境不符。
    if (!std::all_of(output.begin(), output.begin() + global, [](int32_t n) { return n == 32; })) {
        std::cerr << "Expected subgroup width 32" << std::endl;
        return 5;
    }

    // ------------------------------------------------------------------
    // 7. 创建 MMA 内核，绑定参数
    //    arg0 = 输出缓冲区，arg1 = 每个 work-item 的迭代次数
    // ------------------------------------------------------------------
    cl_kernel kernel = clCreateKernel(program, "mma_int8", &status);
    ck(status, "MMA kernel");

    ck(clSetKernelArg(kernel, 0, sizeof(buffer), &buffer), "MMA arg0");
    ck(clSetKernelArg(kernel, 1, sizeof(iterations), &iterations), "MMA arg1");

    // 发射一次内核（不做计时同步，计时阶段按需使用带 event 的版本）。
    auto run = [&]() {
        ck(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr), "MMA launch");
    };

    // 全量校验：把内核输出读回主机，逐元素与解析解比对。
    //   期望值推导：
    //     - 每个工作组的系数 a = (g % 5) - 2，b = ((g / 5) % 5) - 2，
    //       即 a、b 各取 -2..2，覆盖 25 种有符号组合；
    //     - 一次 8×8×16 MMA 让每个累加器元素增加 16*a*b；
    //     - iterations 次循环后公共增量为 iterations * 16 * a * b；
    //     - 第 k 条累加链（0..15）的初值为 (k+1)，其两个 lane 相同，
    //       因此第 j 个输出元素（j = 2k 或 2k+1）的期望值 = 公共增量 + (j/2 + 1)。
    auto validate = [&]() {
        ck(clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, output.size() * sizeof(int32_t), output.data(), 0, nullptr, nullptr), "MMA read");

        size_t bad = 0;
        for (size_t thread = 0; thread < global; ++thread) {
            size_t g = thread / local;
            int32_t expected = int32_t(iterations) * 16 * (int(g % 5) - 2) * (int((g / 5) % 5) - 2);

            for (size_t j = 0; j < 32; ++j) {
                if (output[thread * 32 + j] != expected + int32_t(j / 2 + 1)) {
                    // 最多打印 4 条不匹配记录，避免刷屏。
                    if (bad < 4) {
                        std::cerr << "Mismatch thread=" << thread
                                  << " element=" << j
                                  << " actual=" << output[thread * 32 + j]
                                  << " expected=" << expected + int32_t(j / 2 + 1) << std::endl;
                    }
                    ++bad;
                }
            }
        }
        if (bad) {
            std::cerr << "Validation failed elements=" << bad << std::endl;
            std::exit(6);
        }
    };

    // 先跑一次并校验，确认内核功能正确。
    run();
    validate();

    std::cout << "LG210 native MMA 16 chains 8x8x16 INT8->INT32 subgroup=32 local=" << local
              << " groups=" << groups << " iterations=" << iterations
              << " validation=PASS checked=" << output.size() << std::endl;

    // 两次预热发射，让指令缓存与时钟状态稳定。
    for (int w = 0; w < 2; ++w) {
        run();
    }
    ck(clFinish(queue), "warmup");

    // 单次 launch 的逻辑运算量：
    //   (global / 32) 个 32-lane 子组
    //   × 16 条独立累加链
    //   × 每次 MMA 的 2*8*8*16 = 2048 次运算（乘、加各计一次）
    //   × iterations 次循环
    const long double ops = (global / 32) * 2048.0L * 16 * iterations;
    std::cout << "ops_per_launch=" << std::fixed << std::setprecision(0) << ops << std::endl;

    // ------------------------------------------------------------------
    // 8. 正式计时：3 轮 trial，每轮 launches 次带事件的内核发射
    //    ns  = 本轮所有 launch 的 GPU 事件耗时之和（START→END，单位纳秒）
    //    wall_ms = 主机侧墙钟平均每次 launch 的耗时（仅作参考）
    //    TOPS = 总运算量 / 总耗时(纳秒) / 1000
    // ------------------------------------------------------------------
    for (int trial = 1; trial <= 3; ++trial) {
        long double ns = 0;
        auto wall_begin = std::chrono::steady_clock::now();

        for (unsigned i = 0; i < launches; ++i) {
            cl_event event;
            ck(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, &event), "timed launch");
            ck(clWaitForEvents(1, &event), "wait");

            cl_ulong begin = 0, end = 0;
            ck(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(begin), &begin, nullptr), "start");
            ck(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr), "end");
            if (end <= begin) {
                return 7;
            }
            ns += end - begin;

            ck(clReleaseEvent(event), "event release");
        }

        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_begin).count() / launches;

        std::cout << "trial=" << trial << std::fixed << std::setprecision(6)
                  << " ms_per_launch=" << double(ns / launches / 1e6L)
                  << " wall_ms_per_launch=" << wall_ms
                  << " TOPS=" << double(ops * launches / ns / 1000) << std::endl;
    }

    // ------------------------------------------------------------------
    // 9. 计时结束后再做一次全量校验，排除计时期间的数值异常
    // ------------------------------------------------------------------
    validate();
    std::cout << "POST_TIMING_VALIDATION=PASS checked=" << output.size() << std::endl;

    // ------------------------------------------------------------------
    // 10. 释放 OpenCL 资源
    // ------------------------------------------------------------------
    clReleaseKernel(kernel);
    clReleaseKernel(subgroup);
    clReleaseMemObject(buffer);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}
