// A differentiated function must stay compilable when the counting coverage
// modes instrument it with atomic counter increments. Every function
// (differentiable ones included) gets an atomic counter update under
// -trace-coverage, -trace-function-coverage and -trace-branch-coverage, and
// the auto-diff pass previously rejected those atomics with E41901 followed
// by an internal compiler error.

//TEST:SIMPLE(filecheck=HLSL_LINE):-target hlsl -stage compute -entry computeMain -trace-coverage -profile cs_5_0 -trace-coverage-counter-width 32
//TEST:SIMPLE(filecheck=HLSL_FUNC):-target hlsl -stage compute -entry computeMain -trace-function-coverage -profile cs_5_0 -trace-coverage-counter-width 32
//TEST:SIMPLE(filecheck=HLSL_BRANCH):-target hlsl -stage compute -entry computeMain -trace-branch-coverage -profile cs_5_0 -trace-coverage-counter-width 32
//TEST:SIMPLE(filecheck=SPIRV):-target spirv-asm -stage compute -entry computeMain -trace-function-coverage -trace-branch-coverage

//TEST_INPUT: set outputBuffer = out ubuffer(data=[0], stride=4)
RWStructuredBuffer<float> outputBuffer;

[Differentiable]
float f(float x)
{
    if (x > 0.0f)
        return x * x;
    return 0.0f;
}

[numthreads(1, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    var dp = diffPair(3.0f, 1.0f);
    dp = fwd_diff(f)(dp);
    outputBuffer[0] = dp.d;
}

//HLSL_LINE: InterlockedAdd(_slang_coverage
//HLSL_FUNC: InterlockedAdd(_slang_coverage
//HLSL_BRANCH: InterlockedAdd(_slang_coverage
//SPIRV: OpAtomicIAdd
