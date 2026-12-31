// ============================================================================
//  int8_mma_peak.cl
//  9A1000（LG210）原生 8×8×16 INT8 MMA 吞吐测试内核
//
//  设计要点：
//    1. 每个 32-lane 子组（subgroup）内维护 16 条相互独立的累加链 c0..c15，
//       目的是隐藏 MMA 指令延迟、把流水线喂满，而不是做真实 GEMM；
//    2. 矩阵 A、B 在每个工作组内取统一常量 a、b，由 group id 推导出
//       a、b ∈ {-2,-1,0,1,2}，共 25 种有符号组合（覆盖负值、零值与进位）；
//    3. 每条累加链是一个 int2 向量（两个 32 位累加器 / lane），初值分别为
//       1..16，用于最终校验结果是否被正确累加；
//    4. 内核只测“寄存器驻留的密集 MMA 指令吞吐”，不代表完整 GEMM 或推理速度。
// ============================================================================

// 4 通道有符号 8 位向量，对应一条 MMA 指令的 A/B 操作数（4×int8 = 32 bit）。
typedef signed char i8x4 __attribute__((ext_vector_type(4)));

// 2 通道 32 位整型向量：一条累加链的两个 INT32 累加槽。
typedef int int2v __attribute__((ext_vector_type(2)));

// ----------------------------------------------------------------------------
//  mma_int8：INT8 MMA 吞吐主内核
//
//  参数：
//    out        : 输出缓冲区，每个 work-item 写 32 个 int32
//                 （16 条累加链 × 每条 2 个 lane）
//    iterations : 循环次数，每次循环发射 16 条 MMA 指令
// ----------------------------------------------------------------------------
__kernel void mma_int8(__global int *out, uint iterations) {
    // 组内所有 work-item 共享同一组 a、b，保证结果可解析校验。
    uint group = get_group_id(0);
    char a = (char)((int)(group % 5) - 2);          // a ∈ {-2..2}
    char b = (char)((int)((group / 5) % 5) - 2);    // b ∈ {-2..2}，与 a 组合覆盖 25 种

    // 把标量 a、b 广播成 4 通道向量，作为 MMA 的 A / B 操作数。
    i8x4 av = (i8x4)a, bv = (i8x4)b;

    // 16 条独立累加链，初值分别为 1..16（两个 lane 相同）。
    // 独立链之间没有数据依赖，硬件可以把它们交错发射。
    int2v c0  = (int2v)1;
    int2v c1  = (int2v)2;
    int2v c2  = (int2v)3;
    int2v c3  = (int2v)4;
    int2v c4  = (int2v)5;
    int2v c5  = (int2v)6;
    int2v c6  = (int2v)7;
    int2v c7  = (int2v)8;
    int2v c8  = (int2v)9;
    int2v c9  = (int2v)10;
    int2v c10 = (int2v)11;
    int2v c11 = (int2v)12;
    int2v c12 = (int2v)13;
    int2v c13 = (int2v)14;
    int2v c14 = (int2v)15;
    int2v c15 = (int2v)16;

    // 主循环：每轮对同一组 av、bv 发射 16 条 MMA，结果原地累加到 c0..c15。
    // __builtin_lggpu_v_mma_8816_i8_i8_i32 是厂商扩展内建函数，
    // 对应指令 v_mma.8816.i8.i8.i32（8×8×16，INT8 输入、INT32 累加）。
    // #pragma unroll 1 禁止编译器展开循环，确保测的是指令吞吐而非展开后的代码。
    #pragma unroll 1
    for (uint i = 0; i < iterations; ++i) {
        c0  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c0);
        c1  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c1);
        c2  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c2);
        c3  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c3);
        c4  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c4);
        c5  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c5);
        c6  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c6);
        c7  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c7);
        c8  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c8);
        c9  = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c9);
        c10 = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c10);
        c11 = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c11);
        c12 = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c12);
        c13 = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c13);
        c14 = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c14);
        c15 = __builtin_lggpu_v_mma_8816_i8_i8_i32(av, bv, c15);
    }

    // 写回结果：out[global_id * 32 + 2k]     = 第 k 条链的 lane0 (.s0)
    //           out[global_id * 32 + 2k + 1] = 第 k 条链的 lane1 (.s1)
    // 主机端按同样的下标顺序解析并发校验期望值。
    out[get_global_id(0) * 32 + 0]  = c0.s0;  out[get_global_id(0) * 32 + 1]  = c0.s1;
    out[get_global_id(0) * 32 + 2]  = c1.s0;  out[get_global_id(0) * 32 + 3]  = c1.s1;
    out[get_global_id(0) * 32 + 4]  = c2.s0;  out[get_global_id(0) * 32 + 5]  = c2.s1;
    out[get_global_id(0) * 32 + 6]  = c3.s0;  out[get_global_id(0) * 32 + 7]  = c3.s1;
    out[get_global_id(0) * 32 + 8]  = c4.s0;  out[get_global_id(0) * 32 + 9]  = c4.s1;
    out[get_global_id(0) * 32 + 10] = c5.s0;  out[get_global_id(0) * 32 + 11] = c5.s1;
    out[get_global_id(0) * 32 + 12] = c6.s0;  out[get_global_id(0) * 32 + 13] = c6.s1;
    out[get_global_id(0) * 32 + 14] = c7.s0;  out[get_global_id(0) * 32 + 15] = c7.s1;
    out[get_global_id(0) * 32 + 16] = c8.s0;  out[get_global_id(0) * 32 + 17] = c8.s1;
    out[get_global_id(0) * 32 + 18] = c9.s0;  out[get_global_id(0) * 32 + 19] = c9.s1;
    out[get_global_id(0) * 32 + 20] = c10.s0; out[get_global_id(0) * 32 + 21] = c10.s1;
    out[get_global_id(0) * 32 + 22] = c11.s0; out[get_global_id(0) * 32 + 23] = c11.s1;
    out[get_global_id(0) * 32 + 24] = c12.s0; out[get_global_id(0) * 32 + 25] = c12.s1;
    out[get_global_id(0) * 32 + 26] = c13.s0; out[get_global_id(0) * 32 + 27] = c13.s1;
    out[get_global_id(0) * 32 + 28] = c14.s0; out[get_global_id(0) * 32 + 29] = c14.s1;
    out[get_global_id(0) * 32 + 30] = c15.s0; out[get_global_id(0) * 32 + 31] = c15.s1;
}

// ----------------------------------------------------------------------------
//  subgroup_info：探测内核
//
//  每个 work-item 把自己所在的子组宽度写入 out[global_id]。
//  主机端要求全部等于 32，借此确认运行环境满足 32-lane 子组的假设。
// ----------------------------------------------------------------------------
__kernel void subgroup_info(__global uint *out) {
    out[get_global_id(0)] = get_sub_group_size();
}
