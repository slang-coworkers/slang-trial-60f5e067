// Compile-only regression test for differentiating functions that contain
// each flavor of atomic operation: InterlockedAdd (with and without the
// original-value form), InterlockedCompareExchange, an Atomic<T> member,
// groupshared atomics, texture atomics, and an atomic inside a loop under
// bwd_diff. All of these used to fail with E41901 followed by an internal
// compiler error.

//TEST:SIMPLE(filecheck=SPIRV):-target spirv -stage compute -entry computeMain
//TEST:SIMPLE(filecheck=HLSL):-target hlsl -stage compute -entry computeMain -profile cs_6_6
//TEST:SIMPLE(filecheck=GLSL):-target glsl -stage compute -entry computeMain -profile cs_6_3

//TEST_INPUT: set outputBuffer = out ubuffer(data=[0], stride=4)
RWStructuredBuffer<float> outputBuffer;
//TEST_INPUT: set counters = out ubuffer(data=[0 0 0 0], stride=4)
RWStructuredBuffer<uint> counters;
RWTexture2D<uint> tex;

groupshared uint sharedCounter;

[Differentiable]
float fInterlockedAdd(float x)
{
    InterlockedAdd(counters[0], 1u);
    uint old;
    InterlockedAdd(counters[1], 2u, old);
    return x * x + float(old) * 0.0f;
}

[Differentiable]
float fCompareExchange(float x)
{
    uint original;
    InterlockedCompareExchange(counters[2], 0u, 1u, original);
    return x * x + float(original) * 0.0f;
}

[Differentiable]
float fAtomicMember(float x)
{
    counters[3].add(1u);
    return x * x;
}

[Differentiable]
float fGroupShared(float x)
{
    InterlockedAdd(sharedCounter, 1u);
    return x * x;
}

[Differentiable]
float fTexture(float x)
{
    InterlockedAdd(tex[uint2(0, 0)], 1u);
    return x * x;
}

[Differentiable]
float fLoop(float x)
{
    float t = x;
    for (int i = 0; i < 4; i++)
    {
        InterlockedAdd(counters[0], 1u);
        t = t * x;
    }
    return t;
}

[numthreads(1, 1, 1)]
void computeMain()
{
    outputBuffer[0] =
        fwd_diff(fInterlockedAdd)(diffPair(3.0f, 1.0f)).d +
        fwd_diff(fCompareExchange)(diffPair(3.0f, 1.0f)).d +
        fwd_diff(fAtomicMember)(diffPair(3.0f, 1.0f)).d +
        fwd_diff(fGroupShared)(diffPair(3.0f, 1.0f)).d +
        fwd_diff(fTexture)(diffPair(3.0f, 1.0f)).d +
        fwd_diff(fLoop)(diffPair(3.0f, 1.0f)).d;

    var dpl = diffPair(3.0f, 0.0f);
    bwd_diff(fLoop)(dpl, 1.0f);
    outputBuffer[0] += dpl.d;
}

// SPIRV: OpAtomicIAdd
// SPIRV: OpAtomicIAdd
// SPIRV: OpAtomicCompareExchange
// HLSL: InterlockedAdd
// HLSL: InterlockedCompareExchange
// GLSL: atomicAdd
// GLSL: atomicCompSwap
