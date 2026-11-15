using LLama.Common;
using LLama.Native;

namespace LLama.Unittest
{
    public sealed class LLamaContextTests
        : IDisposable
    {
        private readonly LLamaWeights _weights;
        private readonly LLamaContext _context;
        private readonly ModelParams _params;

        public LLamaContextTests()
        {
            _params = new ModelParams(Constants.GenerativeModelPath2)
            {
                ContextSize = 512,
                BatchSize = 8,
                UBatchSize = 8,
                VocabOnly = false,
                GpuLayerCount = Constants.CIGpuLayerCount,
            };
            _weights = LLamaWeights.LoadFromFile(_params);
            _context = _weights.CreateContext(_params);
        }

        public void Dispose()
        {
            _weights.Dispose();
            _context.Dispose();
        }

        [Fact]
        public void CheckProperties()
        {
            Assert.Equal(_params.ContextSize ?? 0, _context.ContextSize);
            Assert.Equal(960, _context.EmbeddingSize);
            Assert.Equal(49152, _context.Vocab.Count);
        }

        [Fact]
        public void Tokenize()
        {
            var tokens = _context.Tokenize("The quick brown fox");

            Assert.Equal(new LLamaToken[] { 504, 2365, 6354, 16438 }, tokens);
        }

        [Fact]
        public void TokenizeNewline()
        {
            var tokens = _context.Tokenize("\n", false, false);

            Assert.Equal(new LLamaToken[] { 198 }, tokens);
        }

        [Fact]
        public void TokenizeRoundtripSpecialStrings()
        {
            var strings = new[]
            {
                "\t", "\t\t", "\t\t\t",
                "\n\n", "\n\n\n", "\n\n\n\n",
                "\t\n", "\t\n\t\n\n\n\n\t\t",
                "\b", "\v", "\0"
            };

            foreach (var s in strings)
            {
                var tokens = _context.Tokenize(s, false, false);
                var decoder = new StreamingTokenDecoder(_context);
                decoder.AddRange(tokens);

                var str = decoder.Read();

                Assert.Equal(s, str.TrimStart(' '));
            }
        }

        [Fact]
        public void TokenizeEmpty()
        {
            var tokens = _context.Tokenize("", false);

            Assert.Equal(Array.Empty<LLamaToken>(), tokens);
        }

        [Fact]
        public void SaveLoadState()
        {
            // Make sure there's something in the context worth saving
            var batch = new LLamaBatch();
            batch.Add(17, 0, LLamaSeqId.Zero, true);
            _context.Decode(batch);

            using var state1 = _context.GetState();

            var stream = new MemoryStream();
            state1.Save(stream);

            stream.Position = 0;

            using var state2 = LLamaContext.State.Load(stream);

            Assert.Equal(state1.Size, state2.Size);
        }

        [Fact]
        public async Task SaveLoadStateAsync()
        {
            // Make sure there's something in the context worth saving
            var batch = new LLamaBatch();
            batch.Add(17, 0, LLamaSeqId.Zero, true);
            _context.Decode(batch);

            using var state1 = _context.GetState();

            var stream = new MemoryStream();
            await state1.SaveAsync(stream);

            stream.Position = 0;

            using var state2 = await LLamaContext.State.LoadAsync(stream);

            Assert.Equal(state1.Size, state2.Size);
        }

        [Fact]
        public void ModelIsNotHybrid()
        {
            Assert.False(_weights.NativeHandle.IsHybrid);
        }

        [Fact]
        public void SequenceStateWithFlags()
        {
            // Make sure there's something in the context worth saving
            var batch = new LLamaBatch();
            batch.Add(17, 0, LLamaSeqId.Zero, true);
            _context.Decode(batch);

            // Without flags, the same state as the overloads without flags
            var whole = _context.NativeHandle.GetStateSize(LLamaSeqId.Zero);
            Assert.Equal(whole, _context.NativeHandle.GetStateSize(LLamaSeqId.Zero, LLamaStateSeqFlags.None));

            // This model has neither a SWA cache nor a recurrent state: its partial state is its whole state
            Assert.Equal(whole, _context.NativeHandle.GetStateSize(LLamaSeqId.Zero, LLamaStateSeqFlags.PartialOnly));

            // Saved, then loaded back into the sequence with the same flags
            using var state = _context.GetState(LLamaSeqId.Zero, LLamaStateSeqFlags.PartialOnly);
            _context.NativeHandle.MemorySequenceRemove(LLamaSeqId.Zero, -1, -1);
            unsafe
            {
                var read = _context.NativeHandle.SetState((byte*)state.DangerousGetHandle(), state.Size, LLamaSeqId.Zero, LLamaStateSeqFlags.PartialOnly);
                Assert.Equal(state.Size, read);
            }
        }
    }
}
