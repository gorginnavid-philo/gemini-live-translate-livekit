/**
 * TranslationBridge (Modified for Bilingual Text-Only Conference Subtitling):
 * - Reads domain glossary from src/lib/context.txt
 * - Rotates across GEMINI_API_KEY_1..3 every 5 minutes (300s) without resumptionHandle
 * - Outputs TEXT only (no AUDIO tokens consumed, no echo)
 * - Auto-detects French <-> English and keeps publishTranscriptionText intact
 */

import {
  Room,
  RoomEvent,
  LocalAudioTrack,
  AudioSource,
  AudioFrame,
  TrackPublishOptions,
  TrackSource,
  RemoteTrackPublication,
  RemoteParticipant,
  RemoteAudioTrack,
  TrackKind,
  AudioStream,
} from "@livekit/rtc-node";
import WebSocket from "ws";
import fs from "fs";
import path from "path";

export type BridgeStatus = "starting" | "active" | "error" | "closed";

// Load domain context once at module load
function loadDomainContext(): string {
  try {
    const contextPath = path.join(process.cwd(), "src", "lib", "context.txt");
    if (fs.existsSync(contextPath)) {
      return fs.readFileSync(contextPath, "utf-8").trim();
    }
  } catch (err) {
    console.warn("[TranslationBridge] Failed to read src/lib/context.txt:", err);
  }
  return "";
}

const DOMAIN_CONTEXT = loadDomainContext();

// Collect up to 3 rotating API keys from environment variables
function getApiKeys(fallbackKey?: string): string[] {
  const keys = [
    process.env.GEMINI_API_KEY_1,
    process.env.GEMINI_API_KEY_2,
    process.env.GEMINI_API_KEY_3,
    fallbackKey,
    process.env.GEMINI_API_KEY,
  ]
    .map((k) => k?.trim())
    .filter((k): k is string => Boolean(k && k.length > 0));

  // Deduplicate while preserving order
  return Array.from(new Set(keys));
}

export class TranslationBridge {
  private room: Room | null = null;
  private geminiWs: WebSocket | null = null;
  private audioSource: AudioSource | null = null;
  private localTrack: LocalAudioTrack | null = null;
  private publishedTrackSid: string = "";
  private transcriptionSegmentId: number = 0;
  private framesSentToGemini: number = 0;
  private framesReceivedFromGemini: number = 0;
  private resumptionHandle: string | null = null;
  private isReconnecting: boolean = false;
  private stopping: boolean = false;
  private pendingInterimText: string = "";
  private interimTimeout: NodeJS.Timeout | null = null;
  private resetTimer: NodeJS.Timeout | null = null;

  public readonly targetLanguage: string;
  public readonly sessionId: string;
  public readonly identity: string;
  public status: BridgeStatus = "starting";
  public subscriberCount: number = 0;
  public onStop?: () => void;

  // Gemini Live API config
  private readonly apiKeys: string[];
  private currentKeyIndex: number = 0;
  private readonly geminiModel: string = "gemini-3.5-live-translate-preview";
  private readonly sampleRate: number = 24000;
  private readonly inputSampleRate: number = 48000;
  private readonly channels: number = 1;
  private readonly sessionResetIntervalMs: number = 300_000; // 5 minutes

  // LiveKit config
  private readonly livekitUrl: string;
  private readonly livekitApiKey: string;
  private readonly livekitApiSecret: string;
  public readonly systemInstruction: string;

  private geminiSetupComplete: boolean = false;
  private organizerIdentity: string;
  private captureChain: Promise<void> = Promise.resolve();

  constructor(
    sessionId: string,
    targetLanguage: string,
    organizerIdentity: string,
    config: {
      geminiApiKey?: string;
      livekitUrl: string;
      livekitApiKey: string;
      livekitApiSecret: string;
      systemInstruction?: string;
    }
  ) {
    this.sessionId = sessionId;
    this.targetLanguage = targetLanguage;
    this.organizerIdentity = organizerIdentity;
    this.identity = `translator-${targetLanguage}`;
    this.apiKeys = getApiKeys(config.geminiApiKey);
    this.livekitUrl = config.livekitUrl;
    this.livekitApiKey = config.livekitApiKey;
    this.livekitApiSecret = config.livekitApiSecret;

    const baseInstruction = [
      "You are a real-time simultaneous conference interpreter generating live text subtitles.",
      "Rules:",
      "- Automatically detect the spoken language.",
      "- If the speaker speaks French, output ONLY the English translation.",
      "- If the speaker speaks English, output ONLY the French translation.",
      "- Output concise, accurate, natural live subtitles. Do NOT add explanations, notes, or conversational filler.",
      "- Maintain consistency for recurring terms, definitions, and book titles.",
      config.systemInstruction ? `\nAdditional instructions:\n${config.systemInstruction}` : "",
      DOMAIN_CONTEXT ? `\nGLOSSARY & CONTEXT:\n${DOMAIN_CONTEXT}` : "",
    ]
      .filter(Boolean)
      .join("\n")
      .trim();

    this.systemInstruction = baseInstruction;

    if (this.apiKeys.length === 0) {
      throw new Error(
        "No Gemini API keys found. Set GEMINI_API_KEY_1..3 in .env.local."
      );
    }
  }

  private getActiveApiKey(): string {
    return this.apiKeys[this.currentKeyIndex % this.apiKeys.length];
  }

  private rotateApiKey(): string {
    this.currentKeyIndex = (this.currentKeyIndex + 1) % this.apiKeys.length;
    const key = this.getActiveApiKey();
    console.log(
      `[TranslationBridge:${this.targetLanguage}] Rotated to API key #${this.currentKeyIndex + 1}/${this.apiKeys.length}`
    );
    return key;
  }

  private scheduleSessionReset(): void {
    if (this.resetTimer) {
      clearTimeout(this.resetTimer);
    }
    this.resetTimer = setTimeout(() => {
      if (this.status !== "active" || this.stopping) return;
      console.log(
        `[TranslationBridge:${this.targetLanguage}] 5-minute reset triggered: wiping resumptionHandle & rotating API key.`
      );
      this.resumptionHandle = null; // Clear context tokens to stay under 20k TPM
      this.rotateApiKey();
      this.reconnectGemini(false).catch((err) => {
        console.error(
          `[TranslationBridge:${this.targetLanguage}] Error during scheduled reset:`,
          err
        );
      });
    }, this.sessionResetIntervalMs);
  }

  async start(): Promise<void> {
    console.log(
      `[TranslationBridge:${this.targetLanguage}] Starting bridge for session ${this.sessionId} (keys loaded: ${this.apiKeys.length})`
    );

    try {
      await this.joinLiveKitRoom();
      await this.connectGemini();
      await this.subscribeToOrganizer();

      this.status = "active";
      this.scheduleSessionReset();
      console.log(
        `[TranslationBridge:${this.targetLanguage}] Bridge is active (text-only bilingual mode)`
      );
    } catch (error) {
      console.error(
        `[TranslationBridge:${this.targetLanguage}] Failed to start:`,
        error
      );
      this.status = "error";
      throw error;
    }
  }

  async stop(): Promise<void> {
    if (this.status === "closed" || this.stopping) return;
    this.stopping = true;
    console.log(
      `[TranslationBridge:${this.targetLanguage}] Stopping bridge`
    );
    this.status = "closed";

    if (this.resetTimer) {
      clearTimeout(this.resetTimer);
      this.resetTimer = null;
    }
    if (this.interimTimeout) {
      clearTimeout(this.interimTimeout);
      this.interimTimeout = null;
    }
    this.pendingInterimText = "";

    if (this.geminiWs) {
      this.geminiWs.removeAllListeners();
      this.geminiWs.close();
      this.geminiWs = null;
    }

    if (this.room) {
      await this.room.disconnect();
      this.room = null;
    }

    this.audioSource = null;
    this.localTrack = null;
    this.geminiSetupComplete = false;

    if (this.onStop) {
      this.onStop();
    }
  }

  private async joinLiveKitRoom(): Promise<void> {
    const { AccessToken } = await import("livekit-server-sdk");

    const at = new AccessToken(this.livekitApiKey, this.livekitApiSecret, {
      identity: this.identity,
      name: `Translator (${this.targetLanguage.toUpperCase()})`,
    });

    at.addGrant({
      roomJoin: true,
      room: this.sessionId,
      canPublish: true,
      canSubscribe: true,
    });

    const token = await at.toJwt();
    this.room = new Room();

    this.room.on(RoomEvent.Disconnected, () => {
      console.log(
        `[TranslationBridge:${this.targetLanguage}] Disconnected from room`
      );
      this.status = "closed";
    });

    this.room.on(
      RoomEvent.ParticipantDisconnected,
      (participant: RemoteParticipant) => {
        if (participant.identity === this.organizerIdentity) {
          console.log(
            `[TranslationBridge:${this.targetLanguage}] Organizer ${this.organizerIdentity} disconnected, stopping bridge`
          );
          this.stop().catch((err) => {
            console.error(
              `[TranslationBridge:${this.targetLanguage}] Error stopping bridge after organizer disconnect:`,
              err
            );
          });
        }
      }
    );

    await this.room.connect(this.livekitUrl, token, {
      autoSubscribe: false,
      dynacast: false,
    });

    console.log(
      `[TranslationBridge:${this.targetLanguage}] Joined room as ${this.identity}`
    );

    // Keep silent track published for compatibility with UI components expecting it
    this.audioSource = new AudioSource(this.sampleRate, this.channels);
    this.localTrack = LocalAudioTrack.createAudioTrack(
      `translated-audio-${this.targetLanguage}`,
      this.audioSource
    );

    const publishOptions = new TrackPublishOptions();
    publishOptions.source = TrackSource.SOURCE_MICROPHONE;

    await this.room.localParticipant!.publishTrack(
      this.localTrack,
      publishOptions
    );

    const pubs = this.room.localParticipant!.trackPublications;
    for (const [, pub] of pubs) {
      if (pub.track === this.localTrack) {
        this.publishedTrackSid = pub.sid || "";
        break;
      }
    }
  }

  private async connectGemini(): Promise<void> {
    const activeKey = this.getActiveApiKey();
    const wsUrl = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${activeKey}`;

    return new Promise<void>((resolve, reject) => {
      this.geminiWs = new WebSocket(wsUrl, {
  headers: {
    "x-goog-api-key": activeKey,
  },
});

      this.geminiWs.on("open", () => {
        console.log(
          `[TranslationBridge:${this.targetLanguage}] Gemini WebSocket connected (key #${this.currentKeyIndex + 1})`
        );
        this.sendGeminiSetup(this.geminiWs!, false);
      });

      this.geminiWs.on("message", (data: WebSocket.Data) => {
        this.handleGeminiMessage(data);
      });

      this.geminiWs.on("error", (error) => {
        console.error(
          `[TranslationBridge:${this.targetLanguage}] Gemini WebSocket error:`,
          error
        );
        if (!this.geminiSetupComplete) {
          reject(error);
        }
      });

      this.geminiWs.on("close", (code: number, reason: Buffer) => {
        const reasonStr = reason.toString();
        console.log(
          `[TranslationBridge:${this.targetLanguage}] Gemini WebSocket closed`,
          { code, reason: reasonStr }
        );
        if (!this.geminiSetupComplete) {
          reject(
            new Error(
              `Gemini WebSocket closed before setup: code=${code} reason=${reasonStr}`
            )
          );
        } else if (this.status === "active") {
          this.geminiSetupComplete = false;
          this.reconnectGemini(true);
        }
      });

      const checkSetup = setInterval(() => {
        if (this.geminiSetupComplete) {
          clearInterval(checkSetup);
          resolve();
        }
      }, 100);

      setTimeout(() => {
        if (!this.geminiSetupComplete) {
          clearInterval(checkSetup);
          reject(new Error("Gemini setup timeout"));
        }
      }, 15000);
    });
  }

  private async reconnectGemini(useResumption: boolean = false): Promise<void> {
    if (this.isReconnecting || this.stopping) {
      return;
    }
    this.isReconnecting = true;

    try {
      const activeKey = this.getActiveApiKey();
      const wsUrl = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${activeKey}`;
      console.log(
        `[TranslationBridge:${this.targetLanguage}] Reconnecting Gemini WebSocket (key #${this.currentKeyIndex + 1}, useResumption=${useResumption})...`
      );

      const nextWs = new WebSocket(wsUrl, {
  headers: {
    "x-goog-api-key": activeKey,
  },
});
      let nextSetupComplete = false;

      nextWs.on("open", () => {
        this.sendGeminiSetup(nextWs, useResumption);
      });

      nextWs.on("message", (data: WebSocket.Data) => {
        try {
          if (!nextSetupComplete) {
            const msg = JSON.parse(data.toString());
            if (msg.setupComplete) {
              console.log(
                `[TranslationBridge:${this.targetLanguage}] Gemini reconnect setup complete (key #${this.currentKeyIndex + 1})`
              );
              nextSetupComplete = true;
              this.geminiSetupComplete = true;

              const oldWs = this.geminiWs;
              this.geminiWs = nextWs;
              this.isReconnecting = false;

              if (oldWs) {
                oldWs.removeAllListeners();
                oldWs.close();
              }

              // Reschedule next 5-minute rotation
              this.scheduleSessionReset();
              return;
            }
          }
          this.handleGeminiMessage(data);
        } catch (error) {
          console.error(
            `[TranslationBridge:${this.targetLanguage}] Error handling reconnect message:`,
            error
          );
        }
      });

      nextWs.on("error", (error) => {
        console.error(
          `[TranslationBridge:${this.targetLanguage}] Gemini reconnect error:`,
          error
        );
      });

      nextWs.on("close", (code: number, reason: Buffer) => {
        const reasonStr = reason.toString();
        console.log(
          `[TranslationBridge:${this.targetLanguage}] Gemini reconnect WebSocket closed`,
          { code, reason: reasonStr }
        );

        if (this.geminiWs === nextWs) {
          this.geminiSetupComplete = false;
          if (this.status === "active") {
            setTimeout(() => this.reconnectGemini(false), 1000);
          }
        } else {
          this.isReconnecting = false;
          if (this.status === "active" && !nextSetupComplete) {
            this.rotateApiKey();
            setTimeout(() => this.reconnectGemini(false), 2000);
          }
        }
      });
    } catch (error) {
      console.error(
        `[TranslationBridge:${this.targetLanguage}] Gemini reconnect initialization failed:`,
        error
      );
      this.isReconnecting = false;
      if (this.status === "active") {
        setTimeout(() => this.reconnectGemini(false), 5000);
      }
    }
  }

  private sendGeminiSetup(
    ws: WebSocket = this.geminiWs!,
    useResumption: boolean = false
  ): void {
    const setupMessage = {
      setup: {
        model: `models/${this.geminiModel}`,
        systemInstruction: {
          parts: [{ text: this.systemInstruction }],
        },
        generationConfig: {
          responseModalities: ["TEXT"], // Text-only: no audio tokens, no echo
        },
        realtimeInputConfig: {
          automaticActivityDetection: {
            disabled: false,
          },
        },
        sessionResumption:
          useResumption && this.resumptionHandle
            ? { handle: this.resumptionHandle }
            : {},
      },
    };

    console.log(
      `[TranslationBridge:${this.targetLanguage}] Sending Gemini setup (text-only, key #${this.currentKeyIndex + 1}, resuming=${useResumption && !!this.resumptionHandle})`
    );

    ws.send(JSON.stringify(setupMessage));
  }

  private handleGeminiMessage(data: WebSocket.Data): void {
    try {
      const message = JSON.parse(data.toString());

      if (message.setupComplete) {
        console.log(
          `[TranslationBridge:${this.targetLanguage}] Gemini setup complete`
        );
        this.geminiSetupComplete = true;
        return;
      }

      if (message.sessionResumptionUpdate) {
        const update = message.sessionResumptionUpdate;
        if (update.resumable && update.newHandle) {
          this.resumptionHandle = update.newHandle;
        }
      }

      if (message.goAway) {
        console.log(
          `[TranslationBridge:${this.targetLanguage}] Received goAway. Rotating key & reconnecting without old context...`
        );
        this.resumptionHandle = null;
        this.rotateApiKey();
        this.reconnectGemini(false).catch((err) => {
          console.error(
            `[TranslationBridge:${this.targetLanguage}] Error during goAway reconnection:`,
            err
          );
        });
      }

      const serverContent = message?.serverContent;
      const parts = serverContent?.modelTurn?.parts;

      // Handle text response directly from modelTurn.parts (Text-Only mode)
      let extractedText = "";
      if (parts?.length) {
        for (const part of parts) {
          if (part.text) {
            extractedText += part.text;
          }
          // Ignore inlineData audio in text-only mode to prevent echo
        }
      }

      // Fallback if server sends outputTranscription instead
      if (!extractedText && serverContent?.outputTranscription?.text) {
        extractedText = serverContent.outputTranscription.text;
      }

      if (extractedText) {
        const isInterim = !serverContent.turnComplete;
        if (isInterim) {
          this.handleInterimTranscription(extractedText);
        } else {
          if (this.interimTimeout) {
            clearTimeout(this.interimTimeout);
            this.interimTimeout = null;
          }
          const finalText = this.pendingInterimText + extractedText;
          this.pendingInterimText = "";
          console.log(
            `[TranslationBridge:${this.targetLanguage}] Final Subtitle:`,
            finalText.slice(0, 120)
          );
          this.publishTranscriptionText(finalText, false);
        }
      }

      if (serverContent?.turnComplete) {
        if (this.interimTimeout) {
          clearTimeout(this.interimTimeout);
          this.interimTimeout = null;
        }
        if (this.pendingInterimText) {
          this.publishTranscriptionText(this.pendingInterimText, false);
          this.pendingInterimText = "";
        }
        this.transcriptionSegmentId++;
      }
    } catch (error) {
      console.error(
        `[TranslationBridge:${this.targetLanguage}] Error parsing Gemini message:`,
        error
      );
    }
  }

  private async subscribeToOrganizer(): Promise<void> {
    if (!this.room) return;

    const participants = this.room.remoteParticipants;
    for (const [, participant] of participants) {
      if (participant.identity === this.organizerIdentity) {
        this.subscribeToParticipantAudio(participant);
        return;
      }
    }

    console.log(
      `[TranslationBridge:${this.targetLanguage}] Waiting for organizer ${this.organizerIdentity}...`
    );

    this.room.on(
      RoomEvent.TrackPublished,
      (
        publication: RemoteTrackPublication,
        participant: RemoteParticipant
      ) => {
        if (
          participant.identity === this.organizerIdentity &&
          publication.kind === TrackKind.KIND_AUDIO
        ) {
          publication.setSubscribed(true);
        }
      }
    );

    this.room.on(
      RoomEvent.TrackSubscribed,
      (
        track: RemoteAudioTrack,
        publication: RemoteTrackPublication,
        participant: RemoteParticipant
      ) => {
        if (
          participant.identity === this.organizerIdentity &&
          publication.kind === TrackKind.KIND_AUDIO
        ) {
          this.pipeTrackToGemini(track);
        }
      }
    );
  }

  private subscribeToParticipantAudio(participant: RemoteParticipant): void {
    for (const [, publication] of participant.trackPublications) {
      if (publication.kind === TrackKind.KIND_AUDIO) {
        publication.setSubscribed(true);
      }
    }

    this.room!.on(
      RoomEvent.TrackSubscribed,
      (
        track: RemoteAudioTrack,
        pub: RemoteTrackPublication,
        p: RemoteParticipant
      ) => {
        if (
          p.identity === this.organizerIdentity &&
          pub.kind === TrackKind.KIND_AUDIO
        ) {
          this.pipeTrackToGemini(track);
        }
      }
    );
  }

  private pipeTrackToGemini(track: RemoteAudioTrack): void {
    console.log(
      `[TranslationBridge:${this.targetLanguage}] Subscribed to organizer audio track, piping to Gemini`
    );

    const audioStream = new AudioStream(track, {
      sampleRate: this.inputSampleRate,
      numChannels: this.channels,
      frameSizeMs: 100,
    });

    const reader = audioStream.getReader();
    const readLoop = async () => {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        this.sendAudioToGemini(value);
      }
    };

    readLoop().catch((err: Error) => {
      console.error(
        `[TranslationBridge:${this.targetLanguage}] Audio stream error:`,
        err
      );
    });
  }

  private sendAudioToGemini(frame: AudioFrame): void {
    if (
      !this.geminiWs ||
      this.geminiWs.readyState !== WebSocket.OPEN ||
      !this.geminiSetupComplete
    ) {
      return;
    }

    try {
      const int16Data = frame.data;
      const buffer = Buffer.from(
        int16Data.buffer,
        int16Data.byteOffset,
        int16Data.byteLength
      );
      const base64 = buffer.toString("base64");

      this.framesSentToGemini++;
      if (this.framesSentToGemini <= 3 || this.framesSentToGemini % 500 === 0) {
        console.log(
          `[TranslationBridge:${this.targetLanguage}] Sent audio frame #${this.framesSentToGemini} to Gemini`
        );
      }

      const message = {
        realtimeInput: {
          audio: {
            mimeType: `audio/pcm;rate=${this.inputSampleRate}`,
            data: base64,
          },
        },
      };

      this.geminiWs.send(JSON.stringify(message));
    } catch (error) {
      console.error(
        `[TranslationBridge:${this.targetLanguage}] Error sending audio to Gemini:`,
        error
      );
    }
  }

  private handleInterimTranscription(text: string): void {
    this.pendingInterimText += text;

    if (!this.interimTimeout) {
      this.interimTimeout = setTimeout(() => {
        this.flushInterimTranscription();
      }, 150);
    }
  }

  private flushInterimTranscription(): void {
    this.interimTimeout = null;
    if (this.pendingInterimText && this.status === "active") {
      this.publishTranscriptionText(this.pendingInterimText, true);
      this.pendingInterimText = "";
    }
  }

  private async publishTranscriptionText(
    text: string,
    interim: boolean
  ): Promise<void> {
    if (!this.room || !this.room.localParticipant) return;

    try {
      // Broadcast to all participants listening to this bridge's language OR all if none explicitly filtered
      const allRemote = Array.from(this.room.remoteParticipants.values());
      const matched = allRemote
        .filter((p) => p.attributes?.language === this.targetLanguage)
        .map((p) => p.identity);

      const destinationIdentities =
        matched.length > 0 ? matched : allRemote.map((p) => p.identity);

      if (destinationIdentities.length === 0) {
        return;
      }

      const payload = JSON.stringify({
        type: "transcription",
        language: this.targetLanguage,
        segmentId: `${this.targetLanguage}-${this.transcriptionSegmentId}`,
        text,
        final: !interim,
        timestamp: Date.now(),
      });

      await this.room.localParticipant.publishData(
        new TextEncoder().encode(payload),
        {
          reliable: !interim,
          topic: "transcription",
          destination_identities: destinationIdentities,
        }
      );
    } catch (error) {
      console.error(
        `[TranslationBridge:${this.targetLanguage}] Error publishing transcription:`,
        error
      );
    }
  }
}
