using System;

namespace LLama.Native
{
    /// <summary>
    /// How libmtmd reads a video (<c>mtmd_helper_video_init_params</c>): it runs ffprobe, then ffmpeg, and gives the model the sampled
    /// frames in order, with time marks as text. Needs a libmtmd built with <c>MTMD_VIDEO</c> and ffmpeg / ffprobe installed.
    /// </summary>
    public sealed record MtmdVideoOptions
    {
        /// <summary>Frames sampled per second; 0 or less: the libmtmd default (4). A model can impose its own rate (LFM3-VL: 2).</summary>
        public float Fps { get; init; }

        /// <summary>Folder of ffmpeg and ffprobe; null: they are looked up in the PATH.</summary>
        public string? FfmpegFolder { get; init; }

        /// <summary>Milliseconds between two time marks (« [0m05.0s] ») given as text between the frames; null: the libmtmd default (5000); 0: none.</summary>
        public long? TimestampIntervalMs { get; init; }

        /// <summary>Frames only, also for a model that hears the soundtrack of a video (LFM3-Omni).</summary>
        public bool NoSoundtrack { get; init; }

        internal void ApplyTo(ref NativeApi.mtmd_helper_video_init_params p, IntPtr ffmpegFolder)
        {
            if (Fps > 0)
                p.fps_target = Fps;
            p.ffmpeg_bin_dir = ffmpegFolder;
            if (TimestampIntervalMs is long interval)
                p.timestamp_interval_ms = interval;
            p.no_soundtrack = NoSoundtrack ? (byte)1 : (byte)0;
        }
    }

    /// <summary>What ffprobe said of a video (<c>mtmd_helper_video_info</c>), at the rate that will be sampled.</summary>
    /// <param name="Width">Width of the frames given to the model.</param>
    /// <param name="Height">Height of the frames given to the model.</param>
    /// <param name="Fps">Frames sampled per second.</param>
    /// <param name="Frames">Frames that will be sampled; -1 if unknown (duration not in the file).</param>
    public readonly record struct MtmdVideoInfo(uint Width, uint Height, float Fps, int Frames);
}
