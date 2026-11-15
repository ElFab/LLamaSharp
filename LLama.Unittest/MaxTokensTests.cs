using LLama.Abstractions;
using LLama.Common;
using LLama.Native;
using LLama.Sampling;

namespace LLama.Unittest
{
    /// <summary>
    /// MaxTokens is the number of new tokens to generate: the length of the input must not be taken from it.
    /// A message longer than MaxTokens used to get a single token of answer.
    /// </summary>
    public sealed class MaxTokensTests
        : IDisposable
    {
        private const int MaxTokens = 8;

        // Plain text that a model simply continues, no chat template
        private const string Prompt = "Here are the numbers from 1 to 200: 1, 2, 3,";

        private readonly ModelParams _params;
        private readonly LLamaWeights _weights;

        public MaxTokensTests()
        {
            _params = new ModelParams(Constants.GenerativeModelPath2)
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

        /// <summary>
        /// Every end-of-generation token is banned, so an answer can only stop on MaxTokens
        /// </summary>
        private InferenceParams CreateInferenceParams()
        {
            var bans = new Dictionary<LLamaToken, float>();
            for (var i = 0; i < _weights.Vocab.Count; i++)
            {
                var token = (LLamaToken)i;
                if (token.IsEndOfGeneration(_weights.Vocab))
                    bans[token] = float.NegativeInfinity;
            }

            return new InferenceParams
            {
                MaxTokens = MaxTokens,
                SamplingPipeline = new DefaultSamplingPipeline { LogitBias = bans },
            };
        }

        /// <summary>
        /// An input of many more tokens than MaxTokens
        /// </summary>
        private string CreateLongInput()
        {
            var input = string.Join(", ", Enumerable.Range(4, 60)) + ",";
            Assert.True(_weights.Tokenize(input, false, false, System.Text.Encoding.UTF8).Length > MaxTokens * 4);
            return input;
        }

        private static async Task<int> CountAnswerTokens(ILLamaExecutor executor, string text, InferenceParams inferenceParams)
        {
            var count = 0;
            await foreach (var piece in executor.InferAsync(text, inferenceParams, TestContext.Current.CancellationToken))
            {
                // Not generated tokens: when InstructExecutor stops to wait for input, it emits an empty piece then "\n> ".
                // The numbers the model writes are plain ASCII, so no generated token decodes to an empty piece.
                if (piece.Length > 0 && piece != "\n> ")
                    count++;
            }
            return count;
        }

        [Fact]
        public async Task InteractiveExecutor_InputLongerThanMaxTokens_StillGetsMaxTokensOfAnswer()
        {
            using var context = _weights.CreateContext(_params);
            var executor = new InteractiveExecutor(context);
            var inferenceParams = CreateInferenceParams();

            Assert.Equal(MaxTokens, await CountAnswerTokens(executor, Prompt, inferenceParams));
            Assert.Equal(MaxTokens, await CountAnswerTokens(executor, CreateLongInput(), inferenceParams));
        }

        [Fact]
        public async Task InstructExecutor_InputLongerThanMaxTokens_StillGetsMaxTokensOfAnswer()
        {
            using var context = _weights.CreateContext(_params);
            var executor = new InstructExecutor(context);
            var inferenceParams = CreateInferenceParams();

            Assert.Equal(MaxTokens, await CountAnswerTokens(executor, Prompt, inferenceParams));
            Assert.Equal(MaxTokens, await CountAnswerTokens(executor, CreateLongInput(), inferenceParams));
        }
    }
}
