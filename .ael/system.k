import ael
import ael.impl
import ael.ref

# speech-swift is a SwiftPM library and CLI suite for on-device speech models.
# Swift sources are outside AEL's Tree-sitter languages, so claims bind to whole
# files and test files rather than AST symbols. Python scripts under scripts/
# are indexed and owned by the conversion-tooling component.

ael.Requirement("asr_transcription") {
    title = "Qwen3 ASR transcription"
    statement = "Qwen3-ASR transcribes 16 kHz audio to text with optional language selection and a context prompt."
    description = "The batch entry point processes mel features, encodes audio, builds a chat prompt with audio placeholders, and greedily decodes text. The public API lives in Qwen3ASR.swift."
}

ael.Requirement("streaming_asr") {
    title = "Streaming ASR segments"
    statement = "Streaming ASR segments an audio stream with VAD and transcribes each speech span into ordered partial and final segments."
    description = "StreamingASR wraps StreamingVADProcessor and Qwen3ASRModel.transcribe. It resamples non-16 kHz input, skips empty spans after a force-split, and propagates config.context to every transcription call."
}

ael.Requirement("offline_cached_load") {
    title = "Offline cached model load"
    statement = "A complete cached model loads without contacting Hugging Face, and network access happens only for a missing or incomplete cache."
    description = "Cache-first loading checks the local snapshot before using the Hub. An incomplete-download marker forces a verified Hub resume."
}

ael.Requirement("mixed_precision_checkpoints") {
    title = "Mixed-precision checkpoints"
    statement = "Qwen3-ASR loads checkpoints whose quantization config sets bits and group size per module, including quantized encoder and embedding modules."
    description = "Loading validates every parameter name and shape and rejects incompatible checkpoints. A local model folder works in place of a Hub ID."
}

ael.Requirement("forced_asr_prompt") {
    title = "Forced ASR prompt"
    statement = "All Qwen3-ASR checkpoints use the asr_text prompt by default unless the caller opts into auto-language prompting."
    description = "With the model's own auto-language prompt, short mixed Chinese and English clips were sometimes written in wrong scripts. usesAutoLanguagePrompt restores the old behavior."
}

ael.Requirement("echo_draft_decoding") {
    title = "EchoDraft speculative decoding"
    statement = "The decoder can use an EchoDraft draft model loaded from the echodraft folder beside the weights to propose and verify tokens."
    description = "Draft usage is on by default when present, can be disabled with usesDraft while keeping the draft loaded, and records lastDecodeStats. Configuration is validated against the decoder shape before use."
}

ael.Requirement("speech_vad_diarization") {
    title = "Speech VAD and diarization"
    statement = "SpeechVAD detects speech, diarizes speakers, extracts speaker embeddings, and scores diarization output."
    description = "Targets cover Silero and FireRed VAD, Pyannote and Sortformer diarization, WeSpeaker embeddings, and DER scoring."
}

ael.Requirement("tts_synthesis") {
    title = "Speech synthesis"
    statement = "Qwen3TTS, CosyVoiceTTS, and KokoroTTS synthesize speech and cloned or dialogue voices on device."
    description = "Qwen3TTS supports voice cloning and memory management. CosyVoiceTTS parses dialogue and synthesizes speaker turns. KokoroTTS provides lightweight phoneme-driven synthesis."
}

ael.Requirement("speech_to_speech_personaplex") {
    title = "PersonaPlex speech conversation"
    statement = "PersonaPlex streams speech-to-speech conversation through a Mimi codec and a temporal transformer with voice and system prompt presets."
    description = "It supports KV-cache backed streaming responses and configuration validation."
}

ael.Requirement("speech_enhancement") {
    title = "Speech enhancement"
    statement = "SpeechEnhancement suppresses noise with a DeepFilterNet3 network and provides MLX-backed audio processing."
    description = "The target exports config, weights loading, and enhanced audio extraction."
}

ael.Requirement("parakeet_transcription") {
    title = "Parakeet ASR"
    statement = "ParakeetASR transcribes audio with a TDT greedy decoder, mel preprocessing, and vocabulary mapping."
    description = "The model runs on CPU-friendly HTTP/MLX-free pipeline leveraging AudioCommon for audio loading."
}

ael.Requirement("audio_io_models") {
    title = "Audio IO and model downloads"
    statement = "AudioCommon supplies audio loading, streaming playback, ring buffers, WAV writing, tokenizers, and Hub model downloads with integrity markers."
    description = "The downloader serializes per-directory downloads, verifies file lists, and marks incomplete snapshots so they cannot be trusted cache-first."
}

ael.Requirement("realtime_audio_server") {
    title = "Realtime audio server"
    statement = "AudioServer exposes speech-to-text, text-to-speech, and speech-to-speech endpoints over HTTP and WebSocket."
    description = "The server is built on Hummingbird and is launched through AudioServerCLI."
}

ael.Requirement("audio_cli") {
    title = "Audio command line"
    statement = "The audio CLI exposes transcribe, speak, denoise, diarize, align, vad, and respond commands."
    description = "AudioCLILib holds shared commands and AudioCLI is the executable entry point."
}

ael.Requirement("chat_generation") {
    title = "Qwen chat generation"
    statement = "Qwen3Chat generates chat responses with MLX models, a chat template, and configurable sampling."
    description = "The target supports Qwen3.5 MLX and CoreML conversion paths."
}

ael.Requirement("model_conversion_tooling") {
    title = "Model conversion tooling"
    statement = "Python scripts convert and benchmark speech models into MLX, CoreML, and mixed-precision artifacts offline."
    description = "Scripts cover Qwen3 ASR, TTS, CosyVoice, VAD, Speaker, PersonaPlex, Kokoro, DeepFilterNet3, and forced aligner conversion."
}

ael.Constraint("apple_platforms") {
    title = "Apple platform support"
    statement = "Targets build for macOS 15 or newer and iOS 18 or newer with Swift 5.10 tools."
    category = "platform"
    scope = [ref.component("qwen3_asr"), ref.component("speech_vad"), ref.component("qwen3_tts"), ref.component("cosyvoice_tts"), ref.component("personaplex"), ref.component("parakeet_asr"), ref.component("speech_enhancement"), ref.component("kokoro_tts"), ref.component("qwen3_chat"), ref.component("audio_server"), ref.component("audio_cli")]
}

ael.Constraint("on_device_mlx") {
    title = "On-device MLX inference"
    statement = "Neural speech models run on device with MLX under Metal, without requiring an external inference service."
    category = "platform"
    scope = [ref.component("mlx_common"), ref.component("qwen3_asr"), ref.component("speech_vad"), ref.component("qwen3_tts"), ref.component("cosyvoice_tts"), ref.component("personaplex"), ref.component("speech_enhancement"), ref.component("qwen3_chat")]
}

ael.Constraint("fork_scope") {
    title = "Fork stays narrow"
    statement = "This fork stays based on upstream d3f159c and confines changes to Qwen3-ASR loading, prompts, EchoDraft decoding, and download cache integrity."
    description = "The README documents cache-first loading, mixed-precision checkpoints, and the forced ASR prompt. The branch also adds the EchoDraft drafter and incomplete-download marker handling and is not rebased onto current upstream."
    category = "compatibility"
    scope = [ref.component("qwen3_asr"), ref.component("echo_draft"), ref.component("audio_common"), ref.component("mlx_common")]
}

ael.Constraint("apache_attribution") {
    title = "Apache attribution preserved"
    statement = "Ported upstream and third-party code keeps Apache-2.0 attribution and license notes."
    description = "Qwen3-ASR and EchoDraft ports carry upstream copyright and revision notes; Lamitype ships speech-swift license text in its app bundle."
    category = "policy"
    scope = [ref.component("qwen3_asr"), ref.component("echo_draft"), ref.component("audio_common")]
}

ael.Invariant("context_system_prompt") {
    title = "Context stays in the system prompt"
    statement = "A non-empty context is tokenized only between the system tag and its im_end, before the audio tokens, on batch and streaming paths."
    description = "An empty or nil context adds no tokens. StreamingASR threads config.context into every segment transcription call."
    category = "consistency"
    scope = [ref.component("qwen3_asr"), ref.component("qwen3_asr").operation("transcribe"), ref.component("qwen3_asr").operation("transcribe_stream")]
}

ael.Invariant("forced_prompt_default") {
    title = "Forced prompt by default"
    statement = "usesAutoLanguagePrompt defaults to false so checkpoints use the asr_text prompt unless a caller explicitly opts out."
    category = "consistency"
    scope = [ref.component("qwen3_asr"), ref.component("qwen3_asr").operation("transcribe"), ref.component("qwen3_asr").config("uses_auto_language_prompt")]
}

ael.Invariant("mixed_precision_validation") {
    title = "Checkpoint validation is strict"
    statement = "Loading a mixed-precision checkpoint verifies every parameter name and shape and rejects missing, extra, or mismatched parameters."
    description = "Per-module bits and group size drive quantized module construction. Invalid recipes fail before inference."
    category = "safety"
    scope = [ref.component("qwen3_asr"), ref.component("mlx_common"), ref.component("qwen3_asr").operation("load_model")]
}

ael.Invariant("download_cache_authority") {
    title = "Download cache integrity"
    statement = "An unmarked complete local snapshot is trusted without the Hub, while a marked incomplete snapshot requires a verified Hub download first."
    description = "The marker stays until a verified download clears it; concurrent resumes fail while the marker remains, and marker files are hidden from offline listings."
    category = "safety"
    scope = [ref.component("audio_common"), ref.component("audio_common").state("download_cache"), ref.component("audio_common").operation("load_hf_model")]
}

ael.Invariant("streaming_segment_order") {
    title = "Streaming segments stay ordered"
    statement = "Streaming transcription emits non-empty segments with monotonic segment indexes and propagates the configured context."
    description = "Force-splits drain a long utterance without resetting VAD hysteresis, and empty spans after a split are skipped."
    category = "consistency"
    scope = [ref.component("qwen3_asr"), ref.component("qwen3_asr").operation("transcribe_stream"), ref.interface("streaming_segment_stream")]
}

ael.Invariant("echo_draft_validation") {
    title = "Draft configuration is validated"
    statement = "EchoDraft validates its configuration against the decoder shape and rejects unsupported memory and carry variants before decoding."
    description = "A draft folder beside the weights is optional; when absent or disabled the model decodes without speculative tokens."
    category = "safety"
    scope = [ref.component("echo_draft"), ref.component("qwen3_asr"), ref.component("echo_draft").operation("propose_draft_tokens")]
}

ael.Invariant("vad_chunk_contract") {
    title = "VAD consumes fixed chunks"
    statement = "Streaming VAD processes audio in fixed model-sized chunks and carries hysteresis state until reset."
    description = "The processor accepts ordered sample chunks and emits speechStarted and speechEnded events with segment times."
    category = "consistency"
    scope = [ref.component("speech_vad"), ref.component("speech_vad").operation("process_stream"), ref.component("speech_vad").state("streaming_vad_state")]
}

ael.Interface("asr_public_api") {
    title = "Qwen3 ASR public API"
    statement = "Qwen3ASRModel exposes fromPretrained, transcribe with optional context, streaming transcription, and draft toggles."
    mechanism = "api"
    compatibility = "Swift source API; transcribe keeps context optional with default nil and usesAutoLanguagePrompt defaults false."
    preserves = [ref.invariant("context_system_prompt"), ref.invariant("forced_prompt_default")]
}

ael.Interface("streaming_segment_stream") {
    title = "Streaming segment stream"
    statement = "Streaming transcription returns an asynchronous stream of ordered transcription segments."
    mechanism = "stream"
    delivery = "Ordered per stream, segmentIndex monotonic, empty spans skipped."
    preserves = [ref.invariant("streaming_segment_order")]
}

ael.Interface("checkpoint_format") {
    title = "Mixed-precision checkpoint format"
    statement = "Qwen3-ASR checkpoints carry a quantization config with per-module bits and group size alongside weight tensors."
    mechanism = "format"
    compatibility = "Loader accepts mixed per-module recipes, 4-bit, 8-bit, bf16, and float overrides; mismatched names or shapes are rejected."
    preserves = [ref.invariant("mixed_precision_validation")]
}

ael.Component("audio_common") {
    title = "AudioCommon"
    statement = "Provides audio loading, streaming playback, ring buffers, WAV IO, tokenizers, logging, and Hub model downloads."
    description = "HuggingFaceDownloader serializes directory downloads and keeps an incomplete marker until a verified download completes. AudioFileLoader handles resampling."
    uses = [ref.component("swift_transformers_hub")]
    satisfies = [ref.requirement("audio_io_models"), ref.requirement("offline_cached_load")]
    preserves = [ref.invariant("download_cache_authority")]
}

ael.Component("mlx_common") {
    title = "MLXCommon"
    statement = "Shares MLX quantized layers, weight loading helpers, module memory management, and error types across model targets."
    description = "PreQuantizedEmbedding and QuantizedMLP back mixed-precision checkpoints. CommonWeightLoader enforces parameter matching."
    uses = [ref.component("audio_common"), ref.component("mlx_swift")]
    satisfies = [ref.requirement("mixed_precision_checkpoints")]
    preserves = [ref.invariant("mixed_precision_validation")]
}

ael.Component("echo_draft") {
    title = "EchoDraft"
    statement = "Ports the EchoDraft draft model and speculative decoding loop into the Qwen3-ASR decoder path."
    description = "The draft model loads from an echodraft folder beside the weights and validates config against the text decoder shape. Decode rounds synchronize GPU once."
    uses = [ref.component("mlx_common"), ref.component("mlx_swift")]
    satisfies = [ref.requirement("echo_draft_decoding")]
    preserves = [ref.invariant("echo_draft_validation")]
}

ael.Component("speech_vad") {
    title = "SpeechVAD"
    statement = "Implements streaming VAD, diarization pipelines, speaker embeddings, and diarization scoring."
    description = "Silero and FireRed VAD expose streaming processors. Pyannote and Sortformer provide diarization, WeSpeaker provides embeddings, and DER scoring measures output."
    uses = [ref.component("audio_common"), ref.component("mlx_common"), ref.component("mlx_swift")]
    satisfies = [ref.requirement("speech_vad_diarization")]
    preserves = [ref.invariant("vad_chunk_contract")]
}

ael.Component("qwen3_asr") {
    title = "Qwen3ASR"
    statement = "Owns Qwen3 ASR model loading, batch and streaming transcription, forced aligner, EchoDraft decoding, and text preprocessing."
    description = "Qwen3ASRModel holds encoder and decoder. WeightLoading validates checkpoints cache-first. StreamingASR adds VAD segmentation. ForcedAligner predicts word timestamps."
    uses = [ref.component("audio_common"), ref.component("mlx_common"), ref.component("speech_vad"), ref.component("echo_draft"), ref.component("mlx_swift")]
    satisfies = [ref.requirement("asr_transcription"), ref.requirement("streaming_asr"), ref.requirement("offline_cached_load"), ref.requirement("mixed_precision_checkpoints"), ref.requirement("forced_asr_prompt"), ref.requirement("echo_draft_decoding")]
    preserves = [ref.invariant("context_system_prompt"), ref.invariant("forced_prompt_default"), ref.invariant("mixed_precision_validation"), ref.invariant("streaming_segment_order")]
}

ael.Component("qwen3_tts") {
    title = "Qwen3TTS"
    statement = "Synthesizes speech with Qwen3 TTS models including voice cloning and reference-audio conditioning."
    description = "The target owns model configuration, code predictor, decoder, EOS cap, and memory management."
    uses = [ref.component("audio_common"), ref.component("mlx_common"), ref.component("mlx_swift")]
    satisfies = [ref.requirement("tts_synthesis")]
}

ael.Component("cosyvoice_tts") {
    title = "CosyVoiceTTS"
    statement = "Synthesizes multi-speaker dialogue audio through CosyVoice3 MLX models."
    description = "DialogueParser and DialogueSynthesizer split scripted turns and concatenate synthesized audio."
    uses = [ref.component("audio_common"), ref.component("mlx_common"), ref.component("mlx_swift")]
    satisfies = [ref.requirement("tts_synthesis")]
}

ael.Component("personaplex") {
    title = "PersonaPlex"
    statement = "Runs streaming speech-to-speech conversation with Mimi codec, temporal transformer, and KV-cache backed generation."
    description = "Voice and system prompt presets shape responses. Weight loading and quantization live in the target."
    uses = [ref.component("audio_common"), ref.component("mlx_common"), ref.component("mlx_swift")]
    satisfies = [ref.requirement("speech_to_speech_personaplex")]
}

ael.Component("speech_enhancement") {
    title = "SpeechEnhancement"
    statement = "Enhances noisy audio with a DeepFilterNet3 network and MLX-backed processing."
    description = "The target owns STFT processing, weight loading, configuration, and protocol conformances."
    uses = [ref.component("audio_common"), ref.component("mlx_common")]
    satisfies = [ref.requirement("speech_enhancement")]
}

ael.Component("parakeet_asr") {
    title = "ParakeetASR"
    statement = "Transcribes audio with the Parakeet TDT model, mel preprocessing, greedy decoding, and vocabulary mapping."
    description = "The target depends only on AudioCommon and runs without MLX model targets."
    uses = [ref.component("audio_common")]
    satisfies = [ref.requirement("parakeet_transcription")]
}

ael.Component("speech_core") {
    title = "SpeechCore"
    statement = "Provides the voice pipeline state and event model backed by the CSpeechCore binary target."
    description = "PipelineMode, PipelineState, PipelineEvent, and PipelineConfig define turn-taking state for server and CLI use."
    uses = [ref.component("audio_common"), ref.component("speech_core_binary")]
}

ael.Component("kokoro_tts") {
    title = "KokoroTTS"
    statement = "Synthesizes speech from phonemes with compact Kokoro models and bucketed decoders."
    description = "KokoroNetwork and configuration live in the target; tests cover model and end-to-end paths."
    uses = [ref.component("audio_common")]
    satisfies = [ref.requirement("tts_synthesis")]
}

ael.Component("qwen3_chat") {
    title = "Qwen3Chat"
    statement = "Generates chat responses with MLX Qwen3.5 models, chat templates, sampling, and weight loading."
    description = "The target includes chat template formatting, samplers, generation, MLX and CoreML conversion tests."
    uses = [ref.component("audio_common"), ref.component("mlx_common"), ref.component("mlx_swift")]
    satisfies = [ref.requirement("chat_generation")]
}

ael.Component("audio_cli_lib") {
    title = "AudioCLI library"
    statement = "Implements CLI commands for transcription, synthesis, denoising, diarization, speaker embedding, alignment, VAD, and responses."
    description = "AudioCLILib links every model target and audio helper and is driven by the audio executable."
    uses = [ref.component("qwen3_asr"), ref.component("qwen3_tts"), ref.component("cosyvoice_tts"), ref.component("personaplex"), ref.component("speech_vad"), ref.component("speech_enhancement"), ref.component("parakeet_asr"), ref.component("kokoro_tts"), ref.component("audio_common"), ref.component("mlx_swift"), ref.component("swift_argument_parser")]
    satisfies = [ref.requirement("audio_cli")]
}

ael.Component("audio_cli") {
    title = "Audio CLI executable"
    statement = "Launches the audio command-line frontend from main.swift."
    uses = [ref.component("audio_cli_lib")]
    satisfies = [ref.requirement("audio_cli")]
}

ael.Component("audio_server") {
    title = "AudioServer"
    statement = "Serves realtime audio HTTP and WebSocket endpoints over Hummingbird for speech models."
    description = "ModelState tracks loaded model instances; request parameters select transcription, synthesis, or speech-to-speech."
    uses = [ref.component("qwen3_asr"), ref.component("qwen3_tts"), ref.component("cosyvoice_tts"), ref.component("personaplex"), ref.component("speech_enhancement"), ref.component("audio_common"), ref.component("hummingbird")]
    satisfies = [ref.requirement("realtime_audio_server")]
}

ael.Component("audio_server_cli") {
    title = "AudioServer executable"
    statement = "Starts the AudioServer with command line arguments parsed by ArgumentParser."
    uses = [ref.component("audio_server"), ref.component("swift_argument_parser")]
    satisfies = [ref.requirement("realtime_audio_server")]
}

ael.Component("conversion_tooling") {
    title = "Conversion and benchmark scripts"
    statement = "Converts and benchmarks speech models offline with Python scripts for CoreML, MLX, and mixed precision artifacts."
    description = "Scripts invoke coremltools, MLX conversion helpers, and benchmark harnesses on a macOS host. They are not linked into Swift runtime targets."
    satisfies = [ref.requirement("model_conversion_tooling")]
}

ael.Component("mlx_swift") {
    title = "mlx-swift"
    statement = "Provides MLX tensor, neural-network, and fast kernels for on-device model inference."
    external = True
}

ael.Component("swift_transformers_hub") {
    title = "swift-transformers Hub"
    statement = "Provides Hugging Face Hub download and cache APIs used by AudioCommon."
    external = True
}

ael.Component("hummingbird") {
    title = "Hummingbird"
    statement = "Provides the HTTP and WebSocket server framework used by AudioServer."
    external = True
}

ael.Component("swift_argument_parser") {
    title = "swift-argument-parser"
    statement = "Provides command line argument parsing for the audio and audio-server executables."
    external = True
}

ael.Component("speech_core_binary") {
    title = "CSpeechCore binary"
    statement = "Provides the prebuilt SpeechCore XCFramework binary dependency."
    external = True
}

ael.State(ref.component("qwen3_asr"), "loaded_model") {
    title = "Loaded ASR model"
    statement = "One Qwen3ASRModel instance holds encoder, decoder, tokenizer, config, and optional draft state in memory."
    description = "The class is not thread-safe; callers create separate instances for concurrent use. usesDraft toggles speculative decoding without unloading the draft."
    form = "model"
    persistence = "memory"
    access = "owner_only"
    concurrency = "single_owner"
    preserves = [ref.invariant("echo_draft_validation")]
}

ael.State(ref.component("speech_vad"), "streaming_vad_state") {
    title = "Streaming VAD state"
    statement = "The VAD processor keeps rolling window state and speech hysteresis in memory for one stream."
    description = "The processor is created per stream and reset to end detection. Force-splits in StreamingASR do not reset VAD state."
    form = "model"
    persistence = "memory"
    access = "owner_only"
    concurrency = "single_owner"
    preserves = [ref.invariant("vad_chunk_contract")]
}

ael.State(ref.component("audio_common"), "download_cache") {
    title = "Model download cache"
    statement = "A per-model directory under the caches folder stores downloaded weights and an incomplete-download marker."
    description = "DirectoryGate serializes downloads per directory. The incomplete marker stays until a verified Hub download completes."
    form = "cache"
    persistence = "disk"
    access = "shared_write"
    concurrency = "mutex"
    invalidation = "A marked snapshot is unusable cache-first and requires a verified Hub download; the marker is cleared only after verification."
    preserves = [ref.invariant("download_cache_authority")]
}

ael.Operation(ref.component("qwen3_asr"), "load_model") {
    title = "Load ASR model"
    statement = "Resolves a model ID or local folder, downloads only missing or incomplete weights, validates names and shapes, and builds the model."
    description = "A complete local snapshot loads without contacting the Hub. Mixed-precision recipes configure per-module quantization; an optional draft folder beside the weights loads EchoDraft."
    pre = ["The model ID is valid and maps to a cache directory or local folder."]
    post = ["Returned model has validated encoder, decoder, tokenizer, and optional draft components."]
    calls = [ref.component("audio_common").operation("load_hf_model")]
    errors = {incomplete_cache_offline = "A marked snapshot cannot reach the Hub and loading fails.", incompatible_checkpoint = "Missing, extra, or shape-mismatched parameters reject the checkpoint.", draft_unsupported = "An unsupported draft config beside the weights rejects the draft."}
    satisfies = [ref.requirement("offline_cached_load"), ref.requirement("mixed_precision_checkpoints"), ref.requirement("echo_draft_decoding")]
    preserves = [ref.invariant("mixed_precision_validation"), ref.invariant("download_cache_authority")]
}

ael.Operation(ref.component("qwen3_asr"), "transcribe") {
    title = "Transcribe audio"
    statement = "Encodes audio features and greedily decodes recognized text, optionally inserting a context system prompt."
    description = "Context tokens are inserted between the system tag newline and im_end before the user audio tokens. An empty context is equivalent to nil. A missing decoder returns a diagnostic placeholder instead of text."
    pre = ["The model instance is loaded and audio samples are present."]
    post = ["Returned text reflects greedy decoding with optional draft verification."]
    errors = {decoder_not_loaded = "Returns a diagnostic placeholder string instead of recognized text."}
    satisfies = [ref.requirement("asr_transcription"), ref.requirement("forced_asr_prompt")]
    preserves = [ref.invariant("context_system_prompt"), ref.invariant("forced_prompt_default")]
}

ael.Operation(ref.component("qwen3_asr"), "transcribe_stream") {
    title = "Transcribe audio stream"
    statement = "Segments audio with streaming VAD and emits partial and final transcription segments in order."
    description = "Non-16 kHz input is resampled. Each emitted segment calls model.transcribe with the config context, language, and token cap."
    pre = ["The model and VAD are loaded and streaming config is valid."]
    post = ["The returned stream yields non-empty segments with monotonic indexes until completion."]
    calls = [ref.component("qwen3_asr").operation("transcribe")]
    errors = {model_unavailable = "Stream construction fails when the model or VAD cannot run.", cancelled = "Cancelling the consuming task stops segment emission."}
    satisfies = [ref.requirement("streaming_asr")]
    preserves = [ref.invariant("streaming_segment_order"), ref.invariant("context_system_prompt")]
}

ael.Operation(ref.component("echo_draft"), "propose_draft_tokens") {
    title = "Propose draft tokens"
    statement = "Runs the draft model to propose candidate tokens and verifies them against the decoder distribution."
    description = "Each round performs one GPU synchronization. Draft config must match the decoder width, layer count, memory, and carry modes."
    pre = ["A validated EchoDraft config and weights are loaded and usesDraft is true."]
    post = ["Verified tokens advance decoding and lastDecodeStats reflects draft acceptance."]
    errors = {unsupported_config = "Draft validation rejects unsupported memory, carry, width, or layer configuration."}
    satisfies = [ref.requirement("echo_draft_decoding")]
    preserves = [ref.invariant("echo_draft_validation")]
}

ael.Operation(ref.component("speech_vad"), "process_stream") {
    title = "Process VAD stream"
    statement = "Consumes ordered audio chunks and emits speechStarted and speechEnded events with segment times."
    description = "Chunk size follows the model requirement. The processor keeps window and hysteresis state until reset."
    pre = ["Chunks arrive in order and match the model expected sample rate."]
    post = ["Events are emitted in time order and state persists across calls."]
    preserves = [ref.invariant("vad_chunk_contract")]
    satisfies = [ref.requirement("speech_vad_diarization")]
}

ael.Operation(ref.component("speech_vad"), "diarize_audio") {
    title = "Diarize audio"
    statement = "Detects speakers, assigns speaker labels to speech segments, and extracts speaker embeddings."
    description = "Pyannote, Sortformer, and WeSpeaker models share protocol conformances from SpeechVAD."
    pre = ["Audio is non-empty and the diarization model is loaded."]
    post = ["Returned segments carry speaker labels and time bounds."]
    errors = {empty_audio = "No segments are returned for empty input."}
    satisfies = [ref.requirement("speech_vad_diarization")]
}

ael.Operation(ref.component("qwen3_tts"), "synthesize") {
    title = "Synthesize speech"
    statement = "Synthesizes speech audio from text with optional voice cloning reference audio."
    pre = ["The model is loaded and input text is non-empty."]
    post = ["Returned audio is at the model sample rate."]
    errors = {empty_input = "Empty text produces no synthesized audio.", eos_cap = "Generation stops at the configured token cap."}
    satisfies = [ref.requirement("tts_synthesis")]
}

ael.Operation(ref.component("cosyvoice_tts"), "synthesize_dialogue") {
    title = "Synthesize dialogue"
    statement = "Parses multi-speaker dialogue, synthesizes each turn with its speaker voice, and concatenates audio."
    pre = ["Dialogue text is parseable and speaker models are loaded."]
    post = ["Returned audio contains turns in script order."]
    errors = {parse_error = "Malformed dialogue fails before synthesis."}
    satisfies = [ref.requirement("tts_synthesis")]
}

ael.Operation(ref.component("kokoro_tts"), "synthesize_phonemes") {
    title = "Synthesize Kokoro speech"
    statement = "Runs phoneme input through the Kokoro decoder buckets and returns synthesized audio."
    pre = ["Phonemes are non-empty and the Kokoro model is loaded."]
    post = ["Returned audio length matches the chosen decoder bucket."]
    satisfies = [ref.requirement("tts_synthesis")]
}

ael.Operation(ref.component("personaplex"), "stream_conversation") {
    title = "Stream PersonaPlex conversation"
    statement = "Streams speech-to-speech conversation turns through Mimi encoding and temporal transformer decoding."
    pre = ["The model is loaded and a voice preset is selected."]
    post = ["Audio responses stream out until the turn completes."]
    errors = {unsupported_config = "Invalid configuration fails during model setup."}
    satisfies = [ref.requirement("speech_to_speech_personaplex")]
}

ael.Operation(ref.component("speech_enhancement"), "enhance_audio") {
    title = "Enhance noisy audio"
    statement = "Applies DeepFilterNet3 noise suppression to noisy audio and returns enhanced samples."
    pre = ["The enhancement model is loaded and audio is non-empty."]
    post = ["Returned audio has the same channel layout as input."]
    satisfies = [ref.requirement("speech_enhancement")]
}

ael.Operation(ref.component("parakeet_asr"), "transcribe") {
    title = "Transcribe with Parakeet"
    statement = "Extracts mel features, runs the Parakeet TDT decoder, and maps vocabulary ids to text."
    pre = ["The Parakeet model and vocabulary are loaded and audio is non-empty."]
    post = ["Returned text is decoded from the greedy TDT path."]
    satisfies = [ref.requirement("parakeet_transcription")]
}

ael.Operation(ref.component("qwen3_chat"), "generate_text") {
    title = "Generate chat response"
    statement = "Formats chat messages through the template, runs MLX generation with sampling configuration, and returns generated text."
    pre = ["The chat model is loaded and messages are non-empty."]
    post = ["Returned text follows the configured sampling and stop conditions."]
    satisfies = [ref.requirement("chat_generation")]
}

ael.Operation(ref.component("audio_common"), "load_hf_model") {
    title = "Load Hugging Face snapshot"
    statement = "Resolves a model directory cache-first and verifies or downloads missing files from the Hub while maintaining the incomplete marker."
    description = "An unmarked complete snapshot returns without network. A marked or incomplete snapshot requires the Hub and keeps the marker on failure. Concurrent resumes fail while another holder owns the directory gate."
    pre = ["The model ID is valid and the cache directory is writable when a download is required."]
    post = ["Returned directory has a verified complete file set or loading fails."]
    errors = {offline_incomplete = "A marked cache cannot be verified offline and fails without trusting partial files.", hub_file_list_empty = "An empty Hub file list is rejected and the marker stays.", marker_clear_failed = "Verification succeeds but clearing the marker fails and is logged."}
    satisfies = [ref.requirement("offline_cached_load"), ref.requirement("audio_io_models")]
    preserves = [ref.invariant("download_cache_authority")]
}

ael.Operation(ref.component("audio_common"), "play_streaming_audio") {
    title = "Play streaming audio"
    statement = "Plays or buffers streaming audio chunks through the shared audio ring buffer and player."
    pre = ["An audio format and valid sample chunks are supplied."]
    post = ["Chunks are played in order until the stream finishes or stops."]
    satisfies = [ref.requirement("audio_io_models")]
}

ael.Operation(ref.component("audio_server"), "serve_realtime") {
    title = "Serve realtime audio API"
    statement = "Accepts HTTP and WebSocket requests and dispatches transcription, synthesis, and conversation operations."
    pre = ["The server started with Hummingbird and required models are loadable."]
    post = ["Requests receive model output or a structured error response."]
    errors = {model_unavailable = "The server returns an error response when the requested model cannot load."}
    satisfies = [ref.requirement("realtime_audio_server")]
}

ael.Operation(ref.component("audio_cli"), "run_command") {
    title = "Run audio command"
    statement = "Parses a subcommand, runs the selected model operation, and prints or writes its result."
    pre = ["Arguments parse and the referenced model is available."]
    post = ["The command exits with success output or a reported error."]
    errors = {invalid_arguments = "Argument parsing fails with usage output before model work starts."}
    satisfies = [ref.requirement("audio_cli")]
}

ael.Operation(ref.component("conversion_tooling"), "convert_model") {
    title = "Convert speech model"
    statement = "Converts source model weights into CoreML, MLX, or mixed-precision artifacts for on-device inference."
    description = "Conversion scripts accept explicit model paths and output locations and verify generated artifacts before reporting success."
    pre = ["The source checkpoint and conversion dependencies are available on the Mac host."]
    post = ["Converted artifacts and configuration are written to the requested output location."]
    errors = {invalid_config = "Invalid conversion flags exit non-zero before writing artifacts.", missing_weights = "A missing source checkpoint fails conversion with a diagnostic."}
    satisfies = [ref.requirement("model_conversion_tooling")]
}

ael.Flow("batch_transcription_flow") {
    title = "Batch transcription flow"
    statement = "Loading a validated model and transcribing audio yields post-processed-free ASR text with optional context."
    mode = "pipeline"
    trigger = ref.component("qwen3_asr").operation("load_model")
    steps = [
        ref.component("qwen3_asr").operation("load_model"),
        ref.component("qwen3_asr").operation("transcribe")
    ]
    satisfies = [ref.requirement("asr_transcription"), ref.requirement("offline_cached_load")]
    preserves = [ref.invariant("context_system_prompt"), ref.invariant("mixed_precision_validation")]
}

ael.Flow("streaming_transcription_flow") {
    title = "Streaming transcription flow"
    statement = "VAD detects speech spans, each span transcribes with the configured context, and ordered segments stream out."
    mode = "pipeline"
    trigger = ref.component("qwen3_asr").operation("transcribe_stream")
    steps = [
        ref.component("speech_vad").operation("process_stream"),
        ref.component("qwen3_asr").operation("transcribe_stream"),
        "Emit non-empty ordered segments to the consumer"
    ]
    satisfies = [ref.requirement("streaming_asr")]
    preserves = [ref.invariant("streaming_segment_order"), ref.invariant("context_system_prompt")]
}

ael.Flow("model_conversion_flow") {
    title = "Model conversion flow"
    statement = "Offline scripts convert model weights, verify artifacts, and benchmark converted model output on a Mac host."
    mode = "pipeline"
    trigger = ref.component("conversion_tooling").operation("convert_model")
    steps = [
        ref.component("conversion_tooling").operation("convert_model"),
        "Verify converted artifact configuration and run the matching benchmark"
    ]
    satisfies = [ref.requirement("model_conversion_tooling")]
}

ael.Config(ref.component("qwen3_asr"), "uses_auto_language_prompt") {
    title = "Auto language prompt"
    statement = "Enables the model's own auto-language prompt instead of the forced asr_text prompt when set to true."
    description = "Defaults to false because auto-language guessing misidentifies short code-switched clips. Parity runs may opt in."
    set_at = "dynamic"
    values = ["false", "true"]
    default = "false"
}

ael.Config(ref.component("qwen3_asr"), "emit_partial_results") {
    title = "Emit partial results"
    statement = "Emits interim partial transcription segments during streaming when enabled."
    set_at = "dynamic"
    values = ["false", "true"]
    default = "false"
}

ael.Config(ref.component("qwen3_asr"), "max_segment_duration") {
    title = "Maximum segment duration"
    statement = "Forces a split when an active streaming speech segment exceeds the configured seconds."
    set_at = "dynamic"
    default = "10.0"
}

ael.Decision("fork_cache_first_loading") {
    title = "Cache-first model loading"
    statement = "A complete unmarked local model snapshot loads without contacting the Hub; the network is used only for a missing or marked cache."
    rationale = "Lamitype must start and dictate offline and during Hub outages, so a verified local snapshot is authoritative."
    governs = [ref.component("audio_common"), ref.component("audio_common").operation("load_hf_model"), ref.component("audio_common").state("download_cache"), ref.component("qwen3_asr").operation("load_model"), ref.requirement("offline_cached_load")]
    rejected_alternatives = {always_contact_hub = "Model loading would fail offline even when every weight is cached.", trust_any_directory = "A partial download could load as complete and crash or produce garbage."}
}

ael.Decision("download_marker_decision") {
    title = "Incomplete download marker"
    statement = "A directory marker records an interrupted download and blocks cache-first trust until a verified Hub download clears it."
    rationale = "Without a marker, a partial snapshot looks like a complete cache and is used offline instead of being completed."
    governs = [ref.component("audio_common"), ref.component("audio_common").operation("load_hf_model"), ref.component("audio_common").state("download_cache"), ref.invariant("download_cache_authority")]
    rejected_alternatives = {clear_marker_early = "Clearing before verification let a second interruption masquerade as complete.", trust_nonempty = "Trusting any non-empty directory accepts truncated weight files."}
}

ael.Decision("fork_mixed_precision_loader") {
    title = "Per-module mixed-precision loading"
    statement = "Checkpoint quantization config chooses bits and group size per module, and loading validates every parameter name and shape."
    rationale = "Lamitype ships a mixed 6/8-bit model that fits memory; one global bit width cannot represent it and silent shape skips corrupt inference."
    governs = [ref.component("qwen3_asr"), ref.component("mlx_common"), ref.component("qwen3_asr").operation("load_model"), ref.interface("checkpoint_format"), ref.requirement("mixed_precision_checkpoints"), ref.invariant("mixed_precision_validation")]
    assumes = [ref.assumption("checkpoint_module_layout"), ref.assumption("mlx_metal_available")]
    rejected_alternatives = {global_bitwidth = "A single bit width cannot express per-module 6/8-bit recipes.", skip_shape_validation = "Loading mismatched tensors would fail late inside decoding."}
}

ael.Decision("fork_forced_asr_prompt") {
    title = "Forced ASR prompt by default"
    statement = "Every checkpoint uses the asr_text prompt unless the caller enables usesAutoLanguagePrompt."
    rationale = "Short mixed Chinese and English clips were sometimes written in Thai, Arabic, or Korean script with the model's auto-language prompt."
    governs = [ref.component("qwen3_asr"), ref.component("qwen3_asr").operation("transcribe"), ref.component("qwen3_asr").config("uses_auto_language_prompt"), ref.requirement("forced_asr_prompt"), ref.invariant("forced_prompt_default")]
    assumes = [ref.assumption("qwen3_asr_prompt_tokens_stable")]
    rejected_alternatives = {auto_language_default = "Language guessing produced wrong-script output on short code-switched clips.", force_language_argument = "Callers would need to know the language before speaking."}
}

ael.Decision("context_prompt_system_message") {
    title = "Context lives in the system message"
    statement = "An optional context string is tokenized into the system message before the audio tokens in both batch and streaming paths."
    rationale = "Domain vocabulary and names reach the decoder without retraining or appending text to the user's transcript."
    governs = [ref.component("qwen3_asr"), ref.component("qwen3_asr").operation("transcribe"), ref.component("qwen3_asr").operation("transcribe_stream"), ref.interface("asr_public_api"), ref.invariant("context_system_prompt"), ref.requirement("asr_transcription")]
    rejected_alternatives = {append_to_audio_transcript = "Post-processing only substitutes known terms and cannot influence recognition.", new_model_prompt_format = "A new prompt layout would break parity with the tuned checkpoints."}
}

ael.Decision("echo_draft_speculative_decoding") {
    title = "Speculative decoding with EchoDraft"
    statement = "The ASR decoder uses an optional EchoDraft model loaded beside the weights to propose tokens and verify them in one synchronization round."
    rationale = "Speculative decoding reduces decode latency while keeping the same greedy output; an absent or disabled draft falls back cleanly."
    governs = [ref.component("echo_draft"), ref.component("echo_draft").operation("propose_draft_tokens"), ref.component("qwen3_asr").operation("transcribe"), ref.component("qwen3_asr").state("loaded_model"), ref.requirement("echo_draft_decoding"), ref.invariant("echo_draft_validation")]
    assumes = [ref.assumption("draft_folder_optional")]
    rejected_alternatives = {always_use_draft = "A missing draft model would fail the whole load instead of decoding normally.", skip_config_validation = "An incompatible draft config would fail mid-decode."}
}

ael.Decision("streaming_vad_segmentation") {
    title = "VAD-guided streaming segmentation"
    statement = "Streaming transcription segments audio with VAD, force-splits long utterances, and transcribes each bounded span with the configured context."
    rationale = "Bounded speech spans avoid cutting words at fixed windows and let partial and final segments stream while respecting VAD hysteresis."
    governs = [ref.component("qwen3_asr").operation("transcribe_stream"), ref.component("speech_vad").operation("process_stream"), ref.flow("streaming_transcription_flow"), ref.requirement("streaming_asr"), ref.interface("streaming_segment_stream"), ref.invariant("streaming_segment_order")]
    assumes = [ref.assumption("mlx_metal_available")]
    rejected_alternatives = {fixed_window_transcribe = "Fixed windows cut words and duplicate overlap.", transcribe_whole_recording = "Whole-file transcription delays first captions until the recording ends."}
}

ael.Decision("flat_swiftpm_targets") {
    title = "Flat SwiftPM model targets"
    statement = "Each model family and shared concern is its own SwiftPM target with explicit library products and dependencies."
    rationale = "Separate targets keep model dependencies visible, allow iOS and macOS consumers to link only what they need, and isolate tests per model."
    governs = [ref.component("audio_common"), ref.component("mlx_common"), ref.component("speech_vad"), ref.component("qwen3_asr"), ref.component("qwen3_tts"), ref.component("cosyvoice_tts"), ref.component("personaplex"), ref.component("audio_server"), ref.component("audio_cli_lib")]
    rejected_alternatives = {single_umbrella_module = "One module would pull every model dependency and test target into every consumer.", app_owned_inference = "Embedding model code in Lamitype would block CLI and server reuse."}
}

ael.Decision("coreml_offline_conversion") {
    title = "Offline conversion scripts"
    statement = "Model conversion and benchmarking live in Python scripts that run offline instead of inside Swift runtime targets."
    rationale = "coremltools and conversion dependencies stay out of the Swift package runtime, while scripts remain runnable on a Mac host against explicit paths."
    governs = [ref.component("conversion_tooling"), ref.component("conversion_tooling").operation("convert_model"), ref.flow("model_conversion_flow"), ref.requirement("model_conversion_tooling")]
    rejected_alternatives = {in_app_conversion = "Shipping coremltools in the app would bloat runtime dependencies.", runtime_python_dependency = "Swift inference should not depend on a Python environment at runtime."}
}

ael.Assumption("checkpoint_module_layout") {
    title = "Checkpoint module layout is stable"
    statement = "Published Qwen3-ASR checkpoints keep module names and tensor shapes matching the loader configuration."
    if_broken = "Strict name and shape validation rejects the checkpoint and model loading fails."
}

ael.Assumption("qwen3_asr_prompt_tokens_stable") {
    title = "ASR prompt tokens match checkpoints"
    statement = "The special token IDs and asr_text prompt layout match the Qwen3-ASR checkpoint family."
    if_broken = "Transcription recognizes garbage or wrong-language text because the prompt no longer aligns with training."
}

ael.Assumption("mlx_metal_available") {
    title = "MLX Metal runtime is available"
    statement = "Supported Apple Silicon Macs and iOS devices provide the Metal backend required by MLX kernels."
    if_broken = "Model loading or inference fails because MLX cannot execute quantized kernels."
}

ael.Assumption("draft_folder_optional") {
    title = "Draft folder is optional"
    statement = "Checkpoints may omit the echodraft folder beside their weights."
    if_broken = "Model loading fails for checkpoints without an EchoDraft folder even though normal decoding would work."
}

# Ownership and anchors

impl.Bind(ref.component("audio_common")) {
    code = [impl.file("Sources/AudioCommon/HuggingFaceDownloader.swift", purpose = "Cache-first Hub downloads and incomplete marker"), impl.file("Sources/AudioCommon/AudioIO.swift", purpose = "Audio device IO"), impl.file("Sources/AudioCommon/StreamingAudioPlayer.swift", purpose = "Streaming playback"), impl.file("Sources/AudioCommon/AudioFileLoader.swift", purpose = "Audio loading and resampling")]
}

impl.Bind(ref.component("mlx_common")) {
    code = [impl.file("Sources/MLXCommon/WeightLoading.swift", purpose = "Shared weight loading"), impl.file("Sources/MLXCommon/PreQuantizedEmbedding.swift", purpose = "Quantized embedding"), impl.file("Sources/MLXCommon/QuantizedMLP.swift", purpose = "Quantized MLP"), impl.file("Sources/MLXCommon/ModuleMemory.swift", purpose = "Module memory accounting")]
}

impl.Bind(ref.component("echo_draft")) {
    code = [impl.file("Sources/Qwen3ASR/EchoDraft.swift", purpose = "Draft model, validation, and decode loop")]
}

impl.Bind(ref.component("speech_vad")) {
    code = [impl.file("Sources/SpeechVAD/StreamingVADProcessor.swift", purpose = "Streaming VAD events"), impl.file("Sources/SpeechVAD/SileroVAD.swift", purpose = "Silero VAD model"), impl.file("Sources/SpeechVAD/DiarizationPipeline.swift", purpose = "Diarization pipeline"), impl.file("Sources/SpeechVAD/WeSpeaker.swift", purpose = "Speaker embeddings"), impl.file("Sources/SpeechVAD/SortformerDiarizer.swift", purpose = "Sortformer diarization")]
}

impl.Bind(ref.component("qwen3_asr")) {
    code = [impl.file("Sources/Qwen3ASR/Qwen3ASR.swift", purpose = "Model, transcribe, and prompt construction"), impl.file("Sources/Qwen3ASR/WeightLoading.swift", purpose = "Cache-first and mixed-precision model loading"), impl.file("Sources/Qwen3ASR/Quantization.swift", purpose = "Quantization recipe parsing"), impl.file("Sources/Qwen3ASR/StreamingASR.swift", purpose = "VAD-guided streaming transcription"), impl.file("Sources/Qwen3ASR/ForcedAligner.swift", purpose = "Forced alignment")]
}

impl.Bind(ref.component("qwen3_tts")) {
    code = [impl.file("Sources/Qwen3TTS/Qwen3TTS.swift", purpose = "Qwen3 TTS public model")]
}

impl.Bind(ref.component("cosyvoice_tts")) {
    code = [impl.file("Sources/CosyVoiceTTS/CosyVoiceTTS.swift", purpose = "CosyVoice synthesis model"), impl.file("Sources/CosyVoiceTTS/DialogueSynthesizer.swift", purpose = "Dialogue turn synthesis")]
}

impl.Bind(ref.component("personaplex")) {
    code = [impl.file("Sources/PersonaPlex/PersonaPlex.swift", purpose = "PersonaPlex streaming conversation"), impl.file("Sources/PersonaPlex/KVCache.swift", purpose = "KV cache"), impl.file("Sources/PersonaPlex/Configuration.swift", purpose = "Voice and configuration")]
}

impl.Bind(ref.component("speech_enhancement")) {
    code = [impl.file("Sources/SpeechEnhancement/SpeechEnhancement.swift", purpose = "Enhancement entry point"), impl.file("Sources/SpeechEnhancement/DeepFilterNet3Model.swift", purpose = "DeepFilterNet3 network")]
}

impl.Bind(ref.component("parakeet_asr")) {
    code = [impl.file("Sources/ParakeetASR/ParakeetASR.swift", purpose = "Parakeet model and transcribe"), impl.file("Sources/ParakeetASR/TDTGreedyDecoder.swift", purpose = "TDT greedy decoder")]
}

impl.Bind(ref.component("speech_core")) {
    code = [impl.file("Sources/SpeechCore/VoicePipeline.swift", purpose = "Voice pipeline state and events")]
}

impl.Bind(ref.component("kokoro_tts")) {
    code = [impl.file("Sources/KokoroTTS/KokoroTTS.swift", purpose = "Kokoro synthesis")]
}

impl.Bind(ref.component("qwen3_chat")) {
    code = [impl.file("Sources/Qwen3Chat/Qwen35Model.swift", purpose = "Qwen3.5 chat model"), impl.file("Sources/Qwen3Chat/MLXGenerator.swift", purpose = "MLX generation"), impl.file("Sources/Qwen3Chat/ChatTemplate.swift", purpose = "Chat template")]
}

impl.Bind(ref.component("audio_cli_lib")) {
    code = [impl.file("Sources/AudioCLILib/TranscribeCommand.swift", purpose = "Transcribe command"), impl.file("Sources/AudioCLILib/SpeakCommand.swift", purpose = "Speak command"), impl.file("Sources/AudioCLILib/RespondCommand.swift", purpose = "Respond command"), impl.file("Sources/AudioCLILib/AudioCLI.swift", purpose = "CLI command registry")]
}

impl.Bind(ref.component("audio_cli")) {
    code = [impl.file("Sources/AudioCLI/main.swift", purpose = "Executable entry point")]
}

impl.Bind(ref.component("audio_server")) {
    code = [impl.file("Sources/AudioServer/AudioServer.swift", purpose = "HTTP and WebSocket audio server")]
}

impl.Bind(ref.component("audio_server_cli")) {
    code = [impl.file("Sources/AudioServerCLI/AudioServerCommand.swift", purpose = "Server executable arguments")]
}

impl.Bind(ref.component("conversion_tooling")) {
    owns = [impl.glob("scripts/**", purpose = "Offline conversion and benchmark scripts")]
    code = [impl.file("scripts/convert_qwen3_asr_coreml.py", purpose = "CoreML ASR conversion"), impl.file("scripts/convert_qwen3_asr_decoder_coreml.py", purpose = "Decoder CoreML conversion"), impl.file("scripts/convert_qwen35_chat_coreml.py", purpose = "Chat CoreML conversion"), impl.file("scripts/convert_fireredvad.py", purpose = "VAD conversion"), impl.file("scripts/benchmark_asr.py", purpose = "ASR benchmark harness")]
}

impl.Bind(ref.component("qwen3_asr").operation("load_model")) {
    code = [impl.file("Sources/Qwen3ASR/WeightLoading.swift", purpose = "fromPretrained and weight validation"), impl.file("Sources/Qwen3ASR/Qwen3ASR.swift", purpose = "fromPretrained model assembly")]
    verified_by = [impl.file("Tests/Qwen3ASRTests/MixedPrecisionConfigTests.swift", purpose = "Quantization recipe parsing"), impl.file("Tests/Qwen3ASRTests/E2EQuantizationValidationTests.swift", purpose = "Strict missing, extra, and shape mismatch rejection"), impl.file("Tests/AudioCommonTests/IncompleteDownloadMarkerTests.swift", purpose = "Cache-first and incomplete marker behavior")]
    unverified = [impl.Gap {reason = "No unit test loads a real corrupt checkpoint end to end; validation tests exercise synthetic configs and strict checks."}]
}

impl.Bind(ref.component("qwen3_asr").operation("transcribe")) {
    code = [impl.file("Sources/Qwen3ASR/Qwen3ASR.swift", purpose = "transcribe and generateText prompt construction")]
    verified_by = [impl.file("Tests/Qwen3ASRTests/Qwen3ASRTests.swift", purpose = "Prompt and transcribe tests")]
    unverified = [impl.Gap {reason = "ContextInjectionTests rebuilds the system token array by hand instead of calling generateText, so a regression in the real prompt builder would pass."}]
}

impl.Bind(ref.component("qwen3_asr").operation("transcribe_stream")) {
    code = [impl.file("Sources/Qwen3ASR/StreamingASR.swift", purpose = "Streaming segmentation and context forwarding")]
    verified_by = [impl.file("Tests/Qwen3ASRTests/StreamingASRTests.swift", purpose = "Streaming config, LCP helpers, and real-weight streaming")]
    unverified = [impl.Gap {reason = "Real-weight streaming tests skip when models are absent, and no test asserts config.context reaches the model call."}]
}

impl.Bind(ref.component("echo_draft").operation("propose_draft_tokens")) {
    code = [impl.file("Sources/Qwen3ASR/EchoDraft.swift", purpose = "Draft validation and speculative decode loop")]
    verified_by = [impl.file("Tests/Qwen3ASRTests/EchoDraftTests.swift", purpose = "Draft config validation and decode behavior")]
    unverified = [impl.Gap {reason = "No test runs speculative decoding beside real Qwen3-ASR weights."}]
}

impl.Bind(ref.component("speech_vad").operation("process_stream")) {
    code = [impl.file("Sources/SpeechVAD/StreamingVADProcessor.swift", purpose = "Chunked VAD processing")]
    verified_by = [impl.file("Tests/SpeechVADTests/SileroVADTests.swift", purpose = "Silero VAD behavior"), impl.file("Tests/SpeechVADTests/SpeechVADTests.swift", purpose = "VAD protocol behavior")]
}

impl.Bind(ref.component("speech_vad").operation("diarize_audio")) {
    code = [impl.file("Sources/SpeechVAD/DiarizationPipeline.swift", purpose = "Diarization pipeline")]
    verified_by = [impl.file("Tests/SpeechVADTests/DiarizationHelpersTests.swift", purpose = "Diarization helpers"), impl.file("Tests/SpeechVADTests/SortformerTests.swift", purpose = "Sortformer diarization"), impl.file("Tests/SpeechVADTests/WeSpeakerTests.swift", purpose = "Speaker embeddings")]
}

impl.Bind(ref.component("qwen3_tts").operation("synthesize")) {
    code = [impl.file("Sources/Qwen3TTS/Qwen3TTS.swift", purpose = "Qwen3 TTS synthesis")]
    verified_by = [impl.file("Tests/Qwen3TTSTests/Qwen3TTSTests.swift", purpose = "Qwen3 TTS model behavior"), impl.file("Tests/Qwen3TTSTests/EOSCapTests.swift", purpose = "EOS token cap")]
}

impl.Bind(ref.component("cosyvoice_tts").operation("synthesize_dialogue")) {
    code = [impl.file("Sources/CosyVoiceTTS/DialogueSynthesizer.swift", purpose = "Dialogue turn synthesis")]
    verified_by = [impl.file("Tests/CosyVoiceTTSTests/DialogueSynthesizerTests.swift", purpose = "Dialogue synthesis"), impl.file("Tests/CosyVoiceTTSTests/DialogueParserTests.swift", purpose = "Dialogue parsing")]
}

impl.Bind(ref.component("kokoro_tts").operation("synthesize_phonemes")) {
    code = [impl.file("Sources/KokoroTTS/KokoroTTS.swift", purpose = "Kokoro synthesis")]
    verified_by = [impl.file("Tests/KokoroTTSTests/KokoroTTSTests.swift", purpose = "Kokoro model behavior")]
}

impl.Bind(ref.component("personaplex").operation("stream_conversation")) {
    code = [impl.file("Sources/PersonaPlex/PersonaPlex.swift", purpose = "Streaming speech conversation")]
    verified_by = [impl.file("Tests/PersonaPlexTests/PersonaPlexTests.swift", purpose = "PersonaPlex configuration and behavior")]
}

impl.Bind(ref.component("speech_enhancement").operation("enhance_audio")) {
    code = [impl.file("Sources/SpeechEnhancement/SpeechEnhancement.swift", purpose = "Enhancement entry point")]
    verified_by = [impl.file("Tests/SpeechEnhancementTests/SpeechEnhancementTests.swift", purpose = "Enhancement behavior")]
}

impl.Bind(ref.component("parakeet_asr").operation("transcribe")) {
    code = [impl.file("Sources/ParakeetASR/ParakeetASR.swift", purpose = "Parakeet transcribe")]
    verified_by = [impl.file("Tests/ParakeetASRTests/ParakeetASRTests.swift", purpose = "Parakeet transcription tests")]
}

impl.Bind(ref.component("qwen3_chat").operation("generate_text")) {
    code = [impl.file("Sources/Qwen3Chat/MLXGenerator.swift", purpose = "Generation loop"), impl.file("Sources/Qwen3Chat/ChatTemplate.swift", purpose = "Template formatting")]
    verified_by = [impl.file("Tests/Qwen3ChatTests/Qwen3ChatTests.swift", purpose = "Chat generation and sampling tests")]
}

impl.Bind(ref.component("audio_common").operation("load_hf_model")) {
    code = [impl.file("Sources/AudioCommon/HuggingFaceDownloader.swift", purpose = "Download gate, marker, and verification")]
    verified_by = [impl.file("Tests/AudioCommonTests/IncompleteDownloadMarkerTests.swift", purpose = "Marker round trip, cache-first use, concurrent resumes, hidden marker"), impl.file("Tests/AudioCommonTests/ModelLoaderTests.swift", purpose = "Model loader behavior")]
    unverified = [impl.Gap {reason = "No test crashes a download mid-write to prove the marker survives process death."}]
}

impl.Bind(ref.component("audio_common").operation("play_streaming_audio")) {
    code = [impl.file("Sources/AudioCommon/StreamingAudioPlayer.swift", purpose = "Streaming audio playback")]
    verified_by = [impl.file("Tests/AudioCommonTests/StreamingAudioPlayerTests.swift", purpose = "Streaming playback behavior"), impl.file("Tests/AudioCommonTests/E2EStreamingPlaybackTests.swift", purpose = "End-to-end streaming playback")]
}

impl.Bind(ref.component("audio_server").operation("serve_realtime")) {
    code = [impl.file("Sources/AudioServer/AudioServer.swift", purpose = "HTTP and WebSocket endpoints")]
    verified_by = [impl.file("Tests/AudioServerTests/RealtimeAPITests.swift", purpose = "Realtime HTTP API"), impl.file("Tests/AudioServerTests/WebSocketTests.swift", purpose = "WebSocket endpoint behavior")]
}

impl.Bind(ref.component("audio_cli").operation("run_command")) {
    code = [impl.file("Sources/AudioCLI/main.swift", purpose = "CLI entry"), impl.file("Sources/AudioCLILib/AudioCLI.swift", purpose = "Command dispatch")]
    verified_by = [impl.file("Tests/AudioCLITests/AudioCLITests.swift", purpose = "CLI command tests"), impl.file("Tests/AudioCLITests/ErrorHandlingTests.swift", purpose = "CLI error handling")]
}

impl.Bind(ref.component("conversion_tooling").operation("convert_model")) {
    code = [impl.file("scripts/convert_qwen3_asr_coreml.py", purpose = "ASR CoreML conversion script")]
    unverified = [impl.Gap {reason = "Conversion scripts require model weights and a Mac conversion environment; no automated test runs them end to end."}]
}

impl.Bind(ref.interface("asr_public_api")) {
    code = [impl.file("Sources/Qwen3ASR/Qwen3ASR.swift", purpose = "Public model API and transcribe parameters")]
}

impl.Bind(ref.interface("streaming_segment_stream")) {
    code = [impl.file("Sources/Qwen3ASR/StreamingASR.swift", purpose = "AsyncThrowingStream construction and segment emission")]
}

impl.Bind(ref.interface("checkpoint_format")) {
    code = [impl.file("Sources/Qwen3ASR/Quantization.swift", purpose = "Quantization recipe schema"), impl.file("Sources/Qwen3ASR/WeightLoading.swift", purpose = "Checkpoint validation")]
}

impl.Bind(ref.component("qwen3_asr").state("loaded_model")) {
    code = [impl.file("Sources/Qwen3ASR/Qwen3ASR.swift", purpose = "Model instance state and draft toggle")]
}

impl.Bind(ref.component("speech_vad").state("streaming_vad_state")) {
    code = [impl.file("Sources/SpeechVAD/StreamingVADProcessor.swift", purpose = "Processor state and reset")]
}

impl.Bind(ref.component("audio_common").state("download_cache")) {
    code = [impl.file("Sources/AudioCommon/HuggingFaceDownloader.swift", purpose = "Cache layout, DirectoryGate, and marker")]
}

impl.Bind(ref.component("qwen3_asr").config("uses_auto_language_prompt")) {
    code = [impl.file("Sources/Qwen3ASR/Qwen3ASR.swift", purpose = "usesAutoLanguagePrompt property")]
}

impl.Bind(ref.component("qwen3_asr").config("emit_partial_results")) {
    code = [impl.file("Sources/Qwen3ASR/StreamingASR.swift", purpose = "StreamingASRConfig emitPartialResults")]
}

impl.Bind(ref.component("qwen3_asr").config("max_segment_duration")) {
    code = [impl.file("Sources/Qwen3ASR/StreamingASR.swift", purpose = "StreamingASRConfig maxSegmentDuration")]
}

impl.Bind(ref.flow("batch_transcription_flow")) {
    code = [impl.file("Sources/Qwen3ASR/Qwen3ASR.swift", purpose = "Load and transcribe entry points")]
    verified_by = [impl.file("Tests/Qwen3ASRTests/Qwen3ASRTests.swift", purpose = "Batch transcription and prompt tests")]
}

impl.Bind(ref.flow("streaming_transcription_flow")) {
    code = [impl.file("Sources/Qwen3ASR/StreamingASR.swift", purpose = "Streaming flow implementation")]
    verified_by = [impl.file("Tests/Qwen3ASRTests/StreamingASRTests.swift", purpose = "Streaming flow tests")]
}

impl.Bind(ref.flow("model_conversion_flow")) {
    code = [impl.file("scripts/convert_qwen3_asr_coreml.py", purpose = "Conversion flow script")]
}

impl.Bind(ref.requirement("asr_transcription")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/Qwen3ASRTests.swift", purpose = "Prompt and transcribe tests"), impl.file("Tests/Qwen3ASRTests/E2EMixedPrecisionParityTests.swift", purpose = "Opt-in offline parity run")]
    unverified = [impl.Gap {reason = "ContextInjectionTests simulates token layout instead of calling the real prompt builder."}]
}

impl.Bind(ref.requirement("streaming_asr")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/StreamingASRTests.swift", purpose = "Streaming config, LCP, and real-weight streaming tests")]
    unverified = [impl.Gap {reason = "Real-weight streaming tests skip when models are absent."}]
}

impl.Bind(ref.requirement("offline_cached_load")) {
    verified_by = [impl.file("Tests/AudioCommonTests/IncompleteDownloadMarkerTests.swift", purpose = "Unmarked cache-first load without Hub and marked cache behavior")]
    unverified = [impl.Gap {reason = "Qwen3ASR fromPretrained is not exercised offline without model weights in CI."}]
}

impl.Bind(ref.requirement("mixed_precision_checkpoints")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/MixedPrecisionConfigTests.swift", purpose = "Per-module recipe parsing"), impl.file("Tests/Qwen3ASRTests/E2EQuantizationValidationTests.swift", purpose = "Strict name and shape validation")]
    unverified = [impl.Gap {reason = "No CI test downloads and loads the published mixed 6/8-bit checkpoint."}]
}

impl.Bind(ref.requirement("forced_asr_prompt")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/E2EMixedPrecisionParityTests.swift", purpose = "Opt-in parity switches auto-language prompt via environment")]
    unverified = [impl.Gap {reason = "No unit test asserts a wrong-script clip is corrected by the forced prompt."}]
}

impl.Bind(ref.requirement("echo_draft_decoding")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/EchoDraftTests.swift", purpose = "Draft config validation and decode loop")]
    unverified = [impl.Gap {reason = "Speculative decoding is not tested against real ASR weights in CI."}]
}

impl.Bind(ref.requirement("speech_vad_diarization")) {
    verified_by = [impl.file("Tests/SpeechVADTests/SileroVADTests.swift", purpose = "Silero VAD tests"), impl.file("Tests/SpeechVADTests/SortformerTests.swift", purpose = "Sortformer tests"), impl.file("Tests/SpeechVADTests/WeSpeakerTests.swift", purpose = "Speaker embedding tests"), impl.file("Tests/SpeechVADTests/DERScoringTests.swift", purpose = "Diarization error rate scoring")]
    unverified = [impl.Gap {reason = "Benchmark tests may skip or run only with local weights and fixtures."}]
}

impl.Bind(ref.requirement("tts_synthesis")) {
    verified_by = [impl.file("Tests/Qwen3TTSTests/Qwen3TTSTests.swift", purpose = "Qwen3 TTS tests"), impl.file("Tests/CosyVoiceTTSTests/CosyVoiceTTSTests.swift", purpose = "CosyVoice tests"), impl.file("Tests/KokoroTTSTests/KokoroTTSTests.swift", purpose = "Kokoro tests")]
    unverified = [impl.Gap {reason = "Audio quality and real voice cloning need weights and listening checks outside CI."}]
}

impl.Bind(ref.requirement("speech_to_speech_personaplex")) {
    verified_by = [impl.file("Tests/PersonaPlexTests/PersonaPlexTests.swift", purpose = "PersonaPlex tests")]
    unverified = [impl.Gap {reason = "Streaming conversation tests do not run a live microphone session."}]
}

impl.Bind(ref.requirement("speech_enhancement")) {
    verified_by = [impl.file("Tests/SpeechEnhancementTests/SpeechEnhancementTests.swift", purpose = "DeepFilterNet3 tests")]
}

impl.Bind(ref.requirement("parakeet_transcription")) {
    verified_by = [impl.file("Tests/ParakeetASRTests/ParakeetASRTests.swift", purpose = "Parakeet transcription tests")]
}

impl.Bind(ref.requirement("audio_io_models")) {
    verified_by = [impl.file("Tests/AudioCommonTests/IncompleteDownloadMarkerTests.swift", purpose = "Download integrity"), impl.file("Tests/AudioCommonTests/WAVWriterTests.swift", purpose = "WAV writing"), impl.file("Tests/AudioCommonTests/StreamingAudioPlayerTests.swift", purpose = "Streaming playback")]
    unverified = [impl.Gap {reason = "Real audio device playback and microphone capture are not exercised by these unit tests."}]
}

impl.Bind(ref.requirement("realtime_audio_server")) {
    verified_by = [impl.file("Tests/AudioServerTests/RealtimeAPITests.swift", purpose = "Realtime API tests"), impl.file("Tests/AudioServerTests/WebSocketTests.swift", purpose = "WebSocket tests")]
    unverified = [impl.Gap {reason = "Server tests do not run full model inference for every endpoint."}]
}

impl.Bind(ref.requirement("audio_cli")) {
    verified_by = [impl.file("Tests/AudioCLITests/AudioCLITests.swift", purpose = "CLI command tests"), impl.file("Tests/AudioCLITests/ErrorHandlingTests.swift", purpose = "CLI error handling")]
}

impl.Bind(ref.requirement("chat_generation")) {
    verified_by = [impl.file("Tests/Qwen3ChatTests/Qwen3ChatTests.swift", purpose = "Chat models and sampling"), impl.file("Tests/Qwen3ChatTests/Qwen35MLXChatE2ETests.swift", purpose = "MLX chat end-to-end tests")]
    unverified = [impl.Gap {reason = "End-to-end chat tests depend on local model weights."}]
}

impl.Bind(ref.requirement("model_conversion_tooling")) {
    verified_by = [impl.file("Tests/Qwen3ChatTests/Qwen35CoreMLConversionTests.swift", purpose = "CoreML conversion validation")]
    unverified = [impl.Gap {reason = "Most conversion scripts run only on a Mac host with source weights and coremltools."}]
}

impl.Bind(ref.invariant("context_system_prompt")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/Qwen3ASRTests.swift", purpose = "ContextInjectionTests and streaming config test")]
    unverified = [impl.Gap {reason = "Tests rebuild the token array by hand and only assert StreamingASRConfig stores context; neither asserts generateText or StreamingASR forwards it."}]
}

impl.Bind(ref.invariant("forced_prompt_default")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/Qwen3ASRTests.swift", purpose = "Model defaults and prompt tests")]
    unverified = [impl.Gap {reason = "No test asserts the forced prompt is chosen when usesAutoLanguagePrompt stays false."}]
}

impl.Bind(ref.invariant("mixed_precision_validation")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/E2EQuantizationValidationTests.swift", purpose = "Strict missing, extra, and shape mismatch checks"), impl.file("Tests/Qwen3ASRTests/MixedPrecisionConfigTests.swift", purpose = "Invalid recipe rejection")]
    unverified = [impl.Gap {reason = "Validation tests use synthetic fixtures rather than a corrupt real checkpoint."}]
}

impl.Bind(ref.invariant("download_cache_authority")) {
    verified_by = [impl.file("Tests/AudioCommonTests/IncompleteDownloadMarkerTests.swift", purpose = "Unmarked snapshot trusted offline, marked snapshot needs Hub, concurrent resumes fail")]
    unverified = [impl.Gap {reason = "No test crashes mid-download to prove the marker survives process death."}]
}

impl.Bind(ref.invariant("streaming_segment_order")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/StreamingASRTests.swift", purpose = "Segment construction, empty range guard, and streaming tests")]
    unverified = [impl.Gap {reason = "Monotonic ordering across force-splits is not asserted with real weights."}]
}

impl.Bind(ref.invariant("echo_draft_validation")) {
    verified_by = [impl.file("Tests/Qwen3ASRTests/EchoDraftTests.swift", purpose = "Draft config validation tests")]
    unverified = [impl.Gap {reason = "No test checks malformed draft weights beside real ASR weights leave normal decoding available."}]
}

impl.Bind(ref.invariant("vad_chunk_contract")) {
    verified_by = [impl.file("Tests/SpeechVADTests/SileroVADTests.swift", purpose = "Silero chunk processing"), impl.file("Tests/Qwen3ASRTests/StreamingASRTests.swift", purpose = "Streaming VAD integration and force-split")]
    unverified = [impl.Gap {reason = "No test asserts VAD hysteresis state survives a force-split across a full long utterance."}]
}

impl.Bind(ref.constraint("apple_platforms")) {
    unverified = [impl.Gap {reason = "Deployment targets are enforced by package metadata and not by a unit test."}]
}

impl.Bind(ref.constraint("on_device_mlx")) {
    unverified = [impl.Gap {reason = "No test checks that model targets make no network calls during inference."}]
}

impl.Bind(ref.constraint("fork_scope")) {
    unverified = [impl.Gap {reason = "Scope is reviewed from git history and README, not asserted by a test."}]
}

impl.Bind(ref.constraint("apache_attribution")) {
    unverified = [impl.Gap {reason = "License notes are checked by review; no test lints attribution headers."}]
}
