import { getApiBaseUrl } from "@/lib/api";
import type { CopilotAgentMessage, CopilotAgentResponse } from "@/lib/types";

export type LiveVoiceMode = "live" | "translate";

export interface LiveVoiceResult {
  transcript: string;
  response: CopilotAgentResponse | null;
}

export interface LiveVoiceCallbacks {
  onReady?: (model: string) => void;
  onStatus?: (message: string) => void;
  onTranscript?: (text: string) => void;
  onAudioLevel?: (level: number) => void;
}

const TARGET_SAMPLE_RATE = 16000;

export function getLiveWsUrl(): string {
  const httpBase = getApiBaseUrl();
  const wsBase = httpBase.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
  return `${wsBase}/copilot/live`;
}

/** Downsample Float32 audio from sourceRate to 16kHz and encode as PCM16 little-endian. */
export function float32ToPcm16(input: Float32Array, sourceRate: number): ArrayBuffer {
  const ratio = sourceRate / TARGET_SAMPLE_RATE;
  const outputLength = Math.max(1, Math.round(input.length / ratio));
  const buffer = new ArrayBuffer(outputLength * 2);
  const view = new DataView(buffer);

  for (let i = 0; i < outputLength; i++) {
    const srcIdx = Math.min(input.length - 1, Math.floor(i * ratio));
    const sample = Math.max(-1, Math.min(1, input[srcIdx]));
    view.setInt16(i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return buffer;
}

interface BrowserSpeechRecognition {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: (() => void) | null;
  start: () => void;
  stop: () => void;
}

export class CopilotLiveVoiceClient {
  private ws: WebSocket | null = null;
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private processor: ScriptProcessorNode | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private speechRec: BrowserSpeechRecognition | null = null;
  private hasLiveTranscript = false;
  private stopped = false;
  private donePromise: Promise<LiveVoiceResult> | null = null;
  private resolveDone: ((res: LiveVoiceResult) => void) | null = null;
  private rejectDone: ((err: Error) => void) | null = null;

  async start(
    messages: CopilotAgentMessage[],
    mode: LiveVoiceMode = "live",
    callbacks: LiveVoiceCallbacks = {},
  ): Promise<void> {
    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      typeof navigator.mediaDevices.getUserMedia !== "function"
    ) {
      throw new Error("Tu navegador no soporta captura de micrófono.");
    }

    let mediaStream: MediaStream;
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
    } catch {
      throw new Error("No pudimos acceder al micrófono. Verificá los permisos del navegador.");
    }
    this.stream = mediaStream;

    const AudioContextCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioContextCtor) {
      this.cleanupMedia();
      throw new Error("Tu navegador no soporta procesamiento de audio.");
    }

    const audioCtx = new AudioContextCtor();
    this.audioCtx = audioCtx;
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }

    const ws = new WebSocket(getLiveWsUrl());
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    this.donePromise = new Promise<LiveVoiceResult>((resolve, reject) => {
      this.resolveDone = resolve;
      this.rejectDone = reject;
    });

    await new Promise<void>((resolve, reject) => {
      const openTimeout = window.setTimeout(() => {
        reject(new Error("Tiempo de espera agotado al conectar con el Copiloto en vivo."));
      }, 10000);

      ws.onopen = () => {
        const wireMessages = messages.map(({ role, content }) => ({ role, content }));
        ws.send(
          JSON.stringify({
            type: "start",
            mode,
            sample_rate: TARGET_SAMPLE_RATE,
            transcribe_only: true,
            messages: wireMessages,
          }),
        );
      };

      ws.onmessage = (event) => {
        if (typeof event.data !== "string") return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(event.data) as Record<string, unknown>;
        } catch {
          return;
        }

        const type = msg.type;
        if (type === "ready") {
          window.clearTimeout(openTimeout);
          callbacks.onReady?.(typeof msg.model === "string" ? msg.model : "gemini-4-live");
          resolve();
        } else if (type === "status" && typeof msg.message === "string") {
          callbacks.onStatus?.(msg.message);
        } else if (type === "transcript" && typeof msg.text === "string") {
          this.hasLiveTranscript = true;
          callbacks.onTranscript?.(msg.text);
        } else if (type === "done") {
          const transcript =
            typeof msg.transcript === "string" ? msg.transcript.trim() : "";
          const response =
            msg.response && typeof msg.response === "object"
              ? (msg.response as CopilotAgentResponse)
              : null;
          this.resolveDone?.({ transcript, response });
        } else if (type === "error") {
          window.clearTimeout(openTimeout);
          const detail =
            typeof msg.detail === "string"
              ? msg.detail
              : "Error en la sesión de voz con el Copiloto.";
          const err = new Error(detail);
          reject(err);
          this.rejectDone?.(err);
        }
      };

      ws.onerror = () => {
        window.clearTimeout(openTimeout);
        const err = new Error("No pudimos conectar el micrófono con el servidor del Copiloto.");
        reject(err);
        this.rejectDone?.(err);
      };

      ws.onclose = () => {
        window.clearTimeout(openTimeout);
        this.rejectDone?.(new Error("Se cerró la conexión de voz con el Copiloto."));
      };
    });

    // Stream microphone PCM16 chunks once WebSocket is ready
    const sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    this.sourceNode = sourceNode;
    this.processor = processor;

    processor.onaudioprocess = (e) => {
      if (this.stopped || ws.readyState !== WebSocket.OPEN) return;
      const samples = e.inputBuffer.getChannelData(0);

      let sumSq = 0;
      for (let i = 0; i < samples.length; i++) {
        sumSq += samples[i] * samples[i];
      }
      const rms = Math.sqrt(sumSq / Math.max(1, samples.length));
      callbacks.onAudioLevel?.(Math.min(1, rms * 6));

      const pcm = float32ToPcm16(samples, audioCtx.sampleRate);
      ws.send(pcm);
    };

    sourceNode.connect(processor);
    processor.connect(audioCtx.destination);

    // Optional browser SpeechRecognition for instant word-by-word interim preview
    // until Gemini 4 Live emits its authoritative transcript chunks.
    const win = window as unknown as {
      SpeechRecognition?: new () => BrowserSpeechRecognition;
      webkitSpeechRecognition?: new () => BrowserSpeechRecognition;
    };
    const SpeechRecCtor = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (SpeechRecCtor) {
      try {
        const rec = new SpeechRecCtor();
        rec.continuous = true;
        rec.interimResults = true;
        rec.lang = "es-AR";
        rec.onresult = (event) => {
          if (this.stopped || this.hasLiveTranscript) return;
          const parts: string[] = [];
          for (let i = 0; i < event.results.length; i++) {
            const alt = event.results[i]?.[0];
            if (alt?.transcript) parts.push(alt.transcript);
          }
          const combined = parts.join(" ").trim();
          if (combined) callbacks.onTranscript?.(combined);
        };
        rec.onerror = () => {};
        rec.start();
        this.speechRec = rec;
      } catch {
        this.speechRec = null;
      }
    }
  }

  async stop(): Promise<LiveVoiceResult> {
    this.stopped = true;
    this.cleanupMedia();

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "stop" }));
    }

    try {
      if (!this.donePromise) {
        throw new Error("No hay una sesión de voz activa.");
      }
      let timeoutId: number | undefined;
      const timeoutPromise = new Promise<never>((_resolve, reject) => {
        timeoutId = window.setTimeout(() => {
          reject(new Error("Tiempo de espera agotado al transcribir el audio."));
        }, 12000);
      });
      try {
        return await Promise.race([this.donePromise, timeoutPromise]);
      } finally {
        if (timeoutId !== undefined) window.clearTimeout(timeoutId);
      }
    } finally {
      this.closeWs();
    }
  }

  abort(): void {
    this.stopped = true;
    this.cleanupMedia();
    this.closeWs();
  }

  private cleanupMedia(): void {
    if (this.speechRec) {
      try {
        this.speechRec.stop();
      } catch {
        // ignore
      }
      this.speechRec = null;
    }
    try {
      this.processor?.disconnect();
    } catch {
      // ignore
    }
    try {
      this.sourceNode?.disconnect();
    } catch {
      // ignore
    }
    this.processor = null;
    this.sourceNode = null;

    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }

    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
  }

  private closeWs(): void {
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
  }
}
