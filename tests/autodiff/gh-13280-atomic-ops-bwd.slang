//TEST(compute,vulkan):COMPARE_COMPUTE_EX(filecheck-buffer=CHECK):-vk -compute -shaderobj -output-using-type
//TEST(compute):COMPARE_COMPUTE_EX(filecheck-buffer=CHECK):-cuda -compute -shaderobj -output-using-type

// Backward mode counterpart of gh-13280-atomic-ops.slang: an atomic in a
// function differentiated with bwd_diff must not block the reverse-mode
// transformation, and the derivative must be computed as if the atomic
// were a plain non-differentiable store.
//
// Like any other non-differentiable side effect in reverse mode, whether
// the atomic re-executes depends on how much of the primal the propagation
// needs, so this test checks only the derivative.

//TEST_INPUT:ubuffer(data=[0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;
//TEST_INPUT:ubuffer(data=[0 0 0 0], stride=4):out,name=counters
RWStructuredBuffer<uint> counters;

typedef DifferentialPair<float> dpfloat;

[BackwardDifferentiable]
float addCounterBwd(float x)
{
    InterlockedAdd(counters[0], 1u);
    return x * x;
}

[BackwardDifferentiable]
float addCounterBwdLoop(float x)
{
    // An atomic inside a loop under bwd_diff.
    float t = x;
    [MaxIters(4)]
    for (int i = 0; i < 4; i++)
    {
        InterlockedAdd(counters[1], 1u);
        t = t * x;
    }
    return t; // x^5
}

[numthreads(1, 1, 1)]
void computeMain(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    dpfloat dpx = dpfloat(3.0, 0.0);
    __bwd_diff(addCounterBwd)(dpx, 1.0f);
    outputBuffer[0] = dpx.d; // Expect: 6.0

    dpfloat dpy = dpfloat(2.0, 0.0);
    __bwd_diff(addCounterBwdLoop)(dpy, 1.0f);
    outputBuffer[1] = dpy.d; // Expect: 5 * 2^4 = 80.0

    // CHECK: type: float
    // CHECK-NEXT: 6.000000
    // CHECK-NEXT: 80.000000
}
