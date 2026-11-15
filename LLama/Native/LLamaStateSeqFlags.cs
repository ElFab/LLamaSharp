using System;

namespace LLama.Native;

/// <summary>
/// Flags for the sequence state functions taking flags (<see cref="SafeLLamaContextHandle.GetStateSize(LLamaSeqId, LLamaStateSeqFlags)"/>)
/// </summary>
/// <remarks>llama_state_seq_flags</remarks>
[Flags]
public enum LLamaStateSeqFlags
    : uint
{
    /// <summary>
    /// The whole state of the sequence
    /// </summary>
    None = 0,

    /// <summary>
    /// Only the partial states, such as the SWA KV cache or the recurrent state of a hybrid model: the parts of the memory
    /// that cannot be rolled back to an earlier position, and so are worth saving as checkpoints.
    /// With a model that has neither, this is the whole state.
    /// </summary>
    PartialOnly = 1,

    /// <summary>
    /// Keep the tensor data on device buffers: not accessible in host memory, but faster to save and load.
    /// Getting the state of a sequence with this flag invalidates all prior states gotten for that sequence with this flag.
    /// </summary>
    OnDevice = 2,
}
