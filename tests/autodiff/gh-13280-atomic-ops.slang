//TEST:COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -output-using-type

// Regression test for differentiating a function that contains an atomic
// operation: the atomic is a non-differentiable side effect. It must run
// exactly once (in the primal part), and it must neither contribute to the
// derivative nor trip the "unsupported L-value" diagnostic or an internal
// compiler error.

//TEST_INPUT:ubuffer(data=[0 0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;
//TEST_INPUT:ubuffer(data=[0 0 0 0], stride=4):out,name=counters
RWStructuredBuffer<uint> counters;

groupshared uint sharedCounter;

typedef DifferentialPair<float> dpfloat;

[Differentiable]
float addCounter(float x)
{
    InterlockedAdd(counters[0], 1u);
    return x * x;
}

// Original-value form, writing the pre-operation value into an out parameter.
[Differentiable]
float addCounterGetOld(float x)
{
    uint old;
    InterlockedAdd(counters[1], 2u, old);
    return x * x;
}

[Differentiable]
float addSharedCounter(float x)
{
    InterlockedAdd(sharedCounter, 4u);
    return x * x;
}

[numthreads(1, 1, 1)]
void computeMain(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    // d(x^2)/dx = 2x = 6.0; each atomic runs once on the primal path.
    dpfloat dpx = dpfloat(3.0, 1.0);
    dpx = fwd_diff(addCounter)(dpx);
    outputBuffer[0] = dpx.d; // Expect: 6.0
    outputBuffer[1] = float(counters[0]); // Expect: 1.0

    dpfloat dpy = dpfloat(3.0, 1.0);
    dpy = fwd_diff(addCounterGetOld)(dpy);
    outputBuffer[2] = dpy.d; // Expect: 6.0
    outputBuffer[3] = float(counters[1]); // Expect: 2.0

    dpfloat dpz = dpfloat(3.0, 1.0);
    dpz = fwd_diff(addSharedCounter)(dpz);
    outputBuffer[4] = dpz.d; // Expect: 6.0

    // CHECK: type: float
    // CHECK-NEXT: 6.000000
    // CHECK-NEXT: 1.000000
    // CHECK-NEXT: 6.000000
    // CHECK-NEXT: 2.000000
    // CHECK-NEXT: 6.000000
    // CHECK: type: uint32_t
    // CHECK-NEXT: 1
    // CHECK-NEXT: 2
    // CHECK-NEXT: 0
    // CHECK-NEXT: 0
}
