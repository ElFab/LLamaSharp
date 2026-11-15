using LLama.Common;
using LLama.Native;

namespace LLama.Unittest;

/// <summary>
/// Gemma 3 has a sliding window (SWA) KV cache: <see cref="LLamaStateSeqFlags.PartialOnly"/> saves only that cache,
/// which is what can be kept as a checkpoint (the SWA cache cannot be rolled back to an earlier position).
/// </summary>
[Trait("Category", "NoCI")]
public sealed class SequenceStateFlagsTests
    : IDisposable
{
    private readonly ModelParams _params;
    private readonly LLamaWeights _weights;

    public SequenceStateFlagsTests()
    {
        _params = new ModelParams(Constants.MtmdModelPath)
        {
            ContextSize = 1024,
            GpuLayerCount = Constants.CIGpuLayerCount,
        };
        _weights = LLamaWeights.LoadFromFile(_params);
    }

    public void Dispose()
    {
        _weights.Dispose();
    }

    [Fact]
    public void SlidingWindowModel_PartialStateIsSmallerThanTheWholeState()
    {
        using var context = _weights.CreateContext(_params);
        Assert.False(_weights.NativeHandle.IsHybrid);

        var batch = new LLamaBatch();
        var tokens = context.Tokenize("The quick brown fox jumps over the lazy dog.");
        for (var i = 0; i < tokens.Length; i++)
            batch.Add(tokens[i], i, LLamaSeqId.Zero, i == tokens.Length - 1);
        Assert.Equal(DecodeResult.Ok, context.Decode(batch));

        var whole = context.NativeHandle.GetStateSize(LLamaSeqId.Zero, LLamaStateSeqFlags.None);
        var partial = context.NativeHandle.GetStateSize(LLamaSeqId.Zero, LLamaStateSeqFlags.PartialOnly);
        Assert.True(partial > 0);
        Assert.True(partial < whole, $"partial state {partial} should be smaller than the whole state {whole}");

        // The partial state goes back into the sequence it was taken from
        using var state = context.GetState(LLamaSeqId.Zero, LLamaStateSeqFlags.PartialOnly);
        Assert.Equal(partial, state.Size);
        unsafe
        {
            var read = context.NativeHandle.SetState((byte*)state.DangerousGetHandle(), state.Size, LLamaSeqId.Zero, LLamaStateSeqFlags.PartialOnly);
            Assert.Equal(state.Size, read);
        }
    }
}
