using LLama.Common;
using LLama.Native;
using Microsoft.Extensions.Logging.Abstractions;

namespace LLama.Unittest;

[Trait("Category", "NoCI")]
public sealed class MtmdExecutorTests
    : IDisposable
{
    private readonly LLamaWeights _weights;
    private readonly MtmdContextParams _mtmdParams;
    private readonly MtmdWeights _mtmd;
    private readonly ModelParams _modelParams;

    public MtmdExecutorTests()
    {
        _modelParams = new ModelParams(Constants.MtmdModelPath)
        {
            ContextSize = 1024 * 32,
            GpuLayerCount = Constants.CIGpuLayerCount,
        };

        _weights = LLamaWeights.LoadFromFile(_modelParams);

        _mtmdParams = MtmdContextParams.Default();
        _mtmdParams.NThreads = Math.Max(1, Constants.CIGpuLayerCount);
        _mtmdParams.UseGpu = false;

        _mtmd = MtmdWeights.LoadFromFile(Constants.MtmdMmpPath, _weights, _mtmdParams);
    }

    public void Dispose()
    {
        _mtmd.Dispose();
        _weights.Dispose();
    }

    [Fact]
    public async Task InteractiveExecutor_EvaluateChunks_DoesNotRetokenize()
    {
        using var context = _weights.CreateContext(_modelParams, NullLogger.Instance);
        var executor = new InteractiveExecutor(context, _mtmd, NullLogger.Instance);
        var marker = _mtmdParams.MediaMarker ?? NativeApi.MtmdDefaultMarker() ?? "<media>";
        var prompt = $"{marker}\nDescribe the image succinctly.";

        executor.Embeds.Add(_mtmd.LoadMedia(Constants.MtmdImage));

        await foreach (var _ in executor.InferAsync(prompt, new InferenceParams { MaxTokens = 0 }, TestContext.Current.CancellationToken))
        {
            Assert.Fail("Prefill should not emit generated text");
        }

        var diagnostics = executor.GetDiagnostics();
        Assert.Equal(diagnostics.EmbedCount, diagnostics.ConsumedCount);
        Assert.Equal(diagnostics.ConsumedCount, diagnostics.PastCount);
        Assert.Equal(0, diagnostics.PendingEmbedCount);
    }

    [Fact]
    public async Task InstructExecutor_MtmdPromptAdvancesPastTokensOnce()
    {
        using var context = _weights.CreateContext(_modelParams, NullLogger.Instance);
        var executor = new InstructExecutor(context, _mtmd, logger: NullLogger.Instance);
        executor.Embeds.Add(_mtmd.LoadMedia(Constants.MtmdImage));

        var prompt = $"{_mtmdParams.MediaMarker ?? NativeApi.MtmdDefaultMarker() ?? "<media>"} Provide details.";

        await foreach (var _ in executor.InferAsync(prompt, new InferenceParams { MaxTokens = 0 }, TestContext.Current.CancellationToken))
        {
        }

        var diagnostics = executor.GetDiagnostics();
        Assert.Equal(diagnostics.EmbedCount, diagnostics.ConsumedCount);
        Assert.Equal(diagnostics.ConsumedCount, diagnostics.PastCount);
        Assert.Equal(0, diagnostics.PendingEmbedCount);
    }

    [Fact]
    public async Task InteractiveExecutor_TextOnlyInput_TakesTheTextPath()
    {
        using var context = _weights.CreateContext(_modelParams, NullLogger.Instance);
        var executor = new ProbeInteractiveExecutor(context, _mtmd);

        // Without media, a multimodal executor reads its input as a text model does
        Assert.False(await executor.QueuesMtmdChunks("You are a helpful assistant."));
        await foreach (var _ in executor.InferAsync("You are a helpful assistant.", new InferenceParams { MaxTokens = 0 }, TestContext.Current.CancellationToken))
        {
        }
        Assert.False(await executor.QueuesMtmdChunks("What is the capital of France?"));

        // With media, the multimodal tokenizer as before
        executor.Embeds.Add(_mtmd.LoadMedia(Constants.MtmdImage));
        Assert.True(await executor.QueuesMtmdChunks("Describe the image."));
    }

    [Fact]
    public async Task InstructExecutor_TextOnlyInput_TakesTheTextPath()
    {
        using var context = _weights.CreateContext(_modelParams, NullLogger.Instance);
        var executor = new ProbeInstructExecutor(context, _mtmd);

        Assert.False(await executor.QueuesMtmdChunks("You are a helpful assistant."));
        await foreach (var _ in executor.InferAsync("You are a helpful assistant.", new InferenceParams { MaxTokens = 0 }, TestContext.Current.CancellationToken))
        {
        }
        Assert.False(await executor.QueuesMtmdChunks("What is the capital of France?"));

        executor.Embeds.Add(_mtmd.LoadMedia(Constants.MtmdImage));
        Assert.True(await executor.QueuesMtmdChunks("Describe the image."));
    }

    /// <summary>
    /// Tells which path an input takes: the multimodal tokenizer (chunks queued for evaluation) or the text path
    /// </summary>
    private sealed class ProbeInteractiveExecutor(LLamaContext context, MtmdWeights mtmd)
        : InteractiveExecutor(context, mtmd, NullLogger.Instance)
    {
        public async Task<bool> QueuesMtmdChunks(string text)
        {
            await PreprocessInputs(text, new InferStateArgs { Antiprompts = [] }, CancellationToken.None);
            var queued = MtmdChunks is not null;
            DisposeMtmdChunks();
            return queued;
        }
    }

    /// <inheritdoc cref="ProbeInteractiveExecutor"/>
    private sealed class ProbeInstructExecutor(LLamaContext context, MtmdWeights mtmd)
        : InstructExecutor(context, mtmd, logger: NullLogger.Instance)
    {
        public async Task<bool> QueuesMtmdChunks(string text)
        {
            await PreprocessInputs(text, new InferStateArgs { Antiprompts = [] }, CancellationToken.None);
            var queued = MtmdChunks is not null;
            DisposeMtmdChunks();
            return queued;
        }
    }
}
