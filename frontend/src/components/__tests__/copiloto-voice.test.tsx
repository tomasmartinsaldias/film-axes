import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CopilotChatView } from "@/components/CopilotChatView";
import { resetCopilotStoreForTests } from "@/lib/copilotStore";
import * as liveAudio from "@/lib/liveAudio";

describe("CopilotChatView voice & Lette mascot", () => {
  beforeEach(() => {
    window.sessionStorage.clear();
    resetCopilotStoreForTests();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("converts Float32Array to 16kHz PCM16 little-endian bytes", () => {
    const samples = new Float32Array([0, 0.5, -0.5, 1, -1]);
    const buf = liveAudio.float32ToPcm16(samples, 16000);
    expect(buf.byteLength).toBe(10);
    const view = new DataView(buf);
    expect(view.getInt16(0, true)).toBe(0);
    expect(view.getInt16(2, true)).toBeGreaterThan(16000);
    expect(view.getInt16(4, true)).toBeLessThan(-16000);
  });

  it("streams dictated text into prompt box without auto-sending, and shows Lette with headphones", async () => {
    let capturedCallbacks: liveAudio.LiveVoiceCallbacks = {};
    const startSpy = vi
      .spyOn(liveAudio.CopilotLiveVoiceClient.prototype, "start")
      .mockImplementationOnce(async (_msgs, _mode, callbacks) => {
        capturedCallbacks = callbacks ?? {};
      });
    const stopSpy = vi
      .spyOn(liveAudio.CopilotLiveVoiceClient.prototype, "stop")
      .mockResolvedValueOnce({
        transcript: "Busco un thriller nocturno",
        response: null,
      });

    render(<CopilotChatView />);

    expect(screen.queryByTestId("lette-mascot")).not.toBeInTheDocument();

    const micBtn = screen.getByRole("button", { name: "Hablar con el Copiloto" });
    await act(async () => {
      fireEvent.click(micBtn);
    });

    expect(startSpy).toHaveBeenCalledWith([], "live", expect.any(Object));
    const mascot = await screen.findByTestId("lette-mascot");
    expect(mascot).toBeInTheDocument();
    expect(screen.getByTestId("lette-headphones")).toBeInTheDocument();

    act(() => {
      capturedCallbacks.onTranscript?.("Busco un thriller");
    });

    const textarea = screen.getByLabelText("Mensaje para el Copiloto") as HTMLTextAreaElement;
    expect(textarea.value).toBe("Busco un thriller");

    const stopBtn = screen.getByRole("button", { name: "Detener grabación" });
    await act(async () => {
      fireEvent.click(stopBtn);
    });

    expect(stopSpy).toHaveBeenCalledTimes(1);
    await waitFor(() => {
      expect(textarea.value).toBe("Busco un thriller nocturno");
    });
    expect(mascot.getAttribute("data-state")).toBe("exiting");
    // Should NOT auto-send: conversation log is still empty until user clicks Enviar
    expect(screen.queryByRole("log")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Enviar mensaje" })).not.toBeDisabled();
  });
});
